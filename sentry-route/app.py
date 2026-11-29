"""
Streamlit front-end for the equal-zone patrol mission planner
(route_planner.py) -- ENERGY-AWARE VERSION.

Includes a "Battery and wind" section: a neural network (energy_budget.py,
weights in leg_energy_model.json) predicts each mission's battery use for
the forecast wind, and can choose the mission budget so that every mission
fits the usable charge.

Lets someone who has never opened the Python file configure a site --
name, boundary, drone base(s) -- click "Launch", and get the mission map
plus each mission's downloadable .waypoints file, all from a browser
tab. All the actual planning logic still lives in
route_planner.py; this file only wires it to a UI.
"""

import importlib
import os
import sys
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory

# Run relative to this file's own folder regardless of the directory the
# app was launched from, so the module import below and OUTPUT_FOLDER
# below both resolve the same way as running route_planner.py
# directly does.
os.chdir(Path(__file__).resolve().parent)
sys.path.insert(0, str(Path(__file__).resolve().parent))

import folium
import osmnx as ox
import streamlit as st
from streamlit_folium import st_folium

import route_planner as rpez
import energy_budget

# Streamlit reruns this whole file on every interaction, but Python only
# ever reads a module's file from disk on its *first* import -- every
# rerun after that reuses the same cached module object, so edits to
# route_planner.py (made outside this app, e.g. by hand)
# would otherwise be invisible until the whole server process restarts.
# Reloading it explicitly here, on every rerun, means saving a change to
# that file is picked up the next time you click "Launch" -- no restart.
try:
    importlib.invalidate_caches()
except KeyError:
    pass
importlib.reload(rpez)
importlib.reload(energy_budget)
generate_missions = rpez.generate_missions
MAX_FLIGHT_TIME_MIN = rpez.MAX_FLIGHT_TIME_MIN
DRONE_SPEED_MPS = rpez.DRONE_SPEED_MPS

OUTPUT_FOLDER = Path("output")


WIND_DIRECTIONS = {"N": 0, "NE": 45, "E": 90, "SE": 135, "S": 180, "SW": 225, "W": 270, "NW": 315}


def build_summary_text(result, site_label, generated_at, energy=None):
    """
    Plain-text report of one generate_missions() run -- site, drone
    parameters actually used, and per-mission stats -- for pasting into a
    report or keeping as a record. Shown directly in the app (see
    tab_results below) and offered as a download, but never downloaded
    automatically -- building it is cheap, so it's fine to do on every
    successful run regardless of whether it ends up downloaded.
    """
    lines = [
        f"Drone Patrol Mission Planner -- Summary",
        f"Site: {site_label}",
        f"Generated: {generated_at.strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        f"Drone parameters used:",
        f"  Flight time: {result['max_flight_time_min']:.1f} min",
        f"  Cruise speed: {result['drone_speed_mps']:.2f} m/s",
        f"  Round-trip distance budget per mission: {result['max_mission_distance_m']:.0f} m",
        "",
        f"Site: {result['buildings_found']} building(s), {result['clusters']} cluster(s)",
        f"Missions: {len(result['missions'])}",
        f"Total distance: {result['total_distance_m'] / 1000:.2f} km",
        "",
        "Per-mission breakdown:",
    ]
    if energy is not None:
        lines[5:5] = [
            "  Budget mode: learned energy (neural network)",
            f"  Simulated wind: {energy['wind_mps']:.1f} m/s from {energy['wind_label']}",
            f"  Battery (simulated quadcopter): {energy['capacity_mah']:.0f} mAh, usable {energy['usable_mah']:.0f} mAh (80 %)",
        ]
    zones = result.get("zone_status", [])
    if zones:
        blocked = [zone for zone in zones if zone["reason"]]
        lines += [f"Coverage: {len(zones) - len(blocked)} reachable / {len(blocked)} blocked zone(s)"]
        lines += [f"  Zone {zone['index'] + 1}: {zone['reason']}" for zone in blocked]
    pct = mission_battery_pct(result, energy)
    for m in result["missions"]:
        extra = ""
        if pct.get(id(m)) is not None:
            extra = f", predicted {pct[id(m)]:.1f} % of battery" + (" (OVER 80 % USABLE)" if pct[id(m)] > 80 else "")
        lines.append(
            f"  Base {m['base']}, mission {m['local_i']}: {m['length_m'] / 1000:.2f} km, "
            f"{m['building_count']} building(s), {m['waypoint_count']} waypoints{extra}"
        )
    return "\n".join(lines)


def mission_battery_pct(result, energy):
    """Predicted battery use (% of capacity) per mission, keyed by id(mission dict)."""
    if energy is None or not energy.get("energies_mah"):
        return {}
    exported = [m for m in result["missions"] if m["path"] is not None]
    return {id(m): e / energy["capacity_mah"] * 100 for m, e in zip(exported, energy["energies_mah"])}


st.set_page_config(page_title="SentryRoute", layout="wide")

st.title("SentryRoute: drone patrol mission planner")
st.caption(
    "Works for any site -- university, business, neighborhood -- from the "
    "coordinates you provide on the left. Use Load CPUT demo to fill in "
    "the Bellville example."
)

st.session_state.setdefault("boundary_text_input", "")
st.session_state.setdefault("bases_text_input", "")


def load_cput_demo():
    st.session_state.site_name_input = "CPUT Bellville"
    st.session_state.boundary_text_input = rpez.BOUNDARY_TEXT.strip()
    st.session_state.bases_text_input = rpez.BASES_TEXT.strip()
    st.session_state.flight_time_input = float(MAX_FLIGHT_TIME_MIN)
    st.session_state.cruise_speed_input = 5.0
    st.session_state.energy_model_input = False
    st.session_state.wind_speed_input = 0.0
    st.session_state.wind_direction_input = "SE"


def load_cput_wind_demo():
    load_cput_demo()
    st.session_state.flight_time_input = 10.0
    st.session_state.energy_model_input = True
    st.session_state.wind_speed_input = 10.0
    st.session_state.launch_demo = True


# A widget's own session_state key can't be written after that widget has
# already been instantiated in the same run (Streamlit raises on it) --
# so "Validate" in the coordinate-picker tab below stages its result here
# instead of writing straight into boundary_text_input/bases_text_input,
# and this runs once at the top, before those widgets are created, to
# apply it safely.
if "pending_boundary_text" in st.session_state:
    st.session_state["boundary_text_input"] = st.session_state.pop("pending_boundary_text")
if "pending_bases_text" in st.session_state:
    st.session_state["bases_text_input"] = st.session_state.pop("pending_bases_text")

st.session_state.setdefault("pending_boundary_points", [])
st.session_state.setdefault("pending_base_points", [])
st.session_state.setdefault("last_processed_click", None)
st.session_state.setdefault("pick_mode", "Site boundary")
st.session_state.setdefault("coord_center", (0.0, 0.0))
st.session_state.setdefault("coord_zoom", 2)
st.session_state.setdefault("search_pin", None)
st.session_state.setdefault("search_history", [])  # list of (label, lat, lon), most recent first

with st.sidebar:
    st.header("Site configuration")
    st.button("Load CPUT demo", on_click=load_cput_demo,
              help="Fill in the Bellville boundary, base and flight settings.")
    st.button("Run CPUT wind demo", on_click=load_cput_wind_demo,
              help="Check the return trip for each zone at 10 m/s wind and 10 minutes of flight time.")

    site_label = st.text_input(
        "Site name",
        key="site_name_input",
        placeholder="E.g.: XYZ University, ABC Company, ABC Neighborhood",
        help="The name of THIS site, used to name the exported files.",
    )

    boundary_text = st.text_area(
        "Site boundary (manual coordinates)",
        key="boundary_text_input",
        height=150,
        placeholder=(
            "Latitude: -33.9290\nLongitude: 18.6358\nLatitude: -33.9301\n"
            "Longitude: 18.6474\n...\n\n(leave blank to try to find the "
            "boundary automatically from the name above, or use the "
            '"Find Coordinates" tab to click the boundary directly on a map)'
        ),
        help='Paste "Latitude:"/"Longitude:" coordinates read off a map '
             "here, as many points as needed (minimum 3), in boundary "
             'order -- or fill this field automatically from the "Find '
             'Coordinates" tab.',
    )

    bases_text = st.text_area(
        "Drone base(s) (optional)",
        key="bases_text_input",
        height=100,
        placeholder=(
            "Latitude: -33.9319\nLongitude: 18.6433\n\n(leave blank to "
            "automatically place one base at the site's centre)"
        ),
        help='One or more "Latitude:"/"Longitude:" pairs, one per '
             "base/charging hangar. Each mission starts and returns at "
             "the base nearest to it. Leave blank for a base to be "
             "placed automatically at the site's centre.",
    )

    flight_time_min = st.number_input(
        "Drone flight time (minutes)",
        min_value=1.0,
        value=float(MAX_FLIGHT_TIME_MIN),
        step=1.0,
        key="flight_time_input",
        help="Guaranteed minimum flight time on one battery, not the "
             "battery's rated capacity -- if you know your drone can "
             "reliably fly for at least this long, use that number. Each "
             "mission's round-trip distance budget scales with it: a "
             "drone rated for an hour gets longer missions than one "
             "rated for 20 minutes.",
    )

    drone_speed_mps = st.number_input(
        "Drone cruise speed (m/s)",
        min_value=0.1,
        value=float(DRONE_SPEED_MPS),
        step=0.5,
        key="cruise_speed_input",
        help="Speed used to plan each mission's round-trip range, "
             "together with the flight time above. A faster drone covers "
             "more ground in the same flight time, so it also gets a "
             "larger distance budget per mission.",
    )

    st.subheader("Battery and wind (neural network)")
    energy_aware = st.toggle(
        "Energy model ON/OFF",
        value=False,
        key="energy_model_input",
        help="ON: choose a mission budget with the trained battery model and the simulated wind. "
             "OFF: use cruise speed × flight time × 0.8.",
    )
    wind_mps = st.slider("Simulated wind speed (m/s)", min_value=0.0, max_value=50.0,
                         value=0.0, step=0.1, format="%.1f", key="wind_speed_input",
                         help="The planner uses this value only when the energy model is ON.")
    wind_label = st.selectbox("Wind comes from", list(WIND_DIRECTIONS), index=3, key="wind_direction_input",
                              help="Direction the wind blows FROM (the Cape Town south-easter is SE).")

    launch = st.button("Launch", type="primary", use_container_width=True)
    launch_demo = st.session_state.pop("launch_demo", False)
    launch = launch or launch_demo
    if launch and not site_label.strip():
        st.warning("Enter a site name before launching (even if you paste a boundary "
                    "manually, this name is used to name the exported files).")
        launch = False

st.session_state.setdefault("result", None)
st.session_state.setdefault("log_lines", [])

# Recalculate flight settings for the launched site. Site and coordinate
# changes need an explicit Launch.
site_config = (site_label.strip(), boundary_text, bases_text)
wind_config = (wind_mps, wind_label) if energy_aware else None
plan_config = (site_config, flight_time_min, drone_speed_mps, energy_aware, wind_config)
last_plan = st.session_state.get("plan_config")
same_site = last_plan is not None and last_plan[0] == site_config

if launch or (same_site and plan_config != last_plan):
    log_lines = []
    log_box = st.empty()
    info = None

    def log(msg):
        log_lines.append(msg)
        log_box.text("\n".join(log_lines))

    try:
        with st.spinner("Generating missions... A new area may take time to load from OpenStreetMap."):
            OUTPUT_FOLDER.mkdir(exist_ok=True)
            if "mission_output" not in st.session_state:
                st.session_state.mission_output = TemporaryDirectory(prefix="plan_", dir=OUTPUT_FOLDER)
            output_folder = Path(st.session_state.mission_output.name)
            if energy_aware:
                log("Energy-aware mode: searching the largest budget that fits the battery...")
                result, info = energy_budget.learned_plan(
                    generate_missions, site_label, boundary_text, bases_text, output_folder,
                    flight_time_min, drone_speed_mps, wind_mps, WIND_DIRECTIONS[wind_label], log=log,
                )
                if result["ok"]:
                    result["max_flight_time_min"] = flight_time_min
            else:
                result = generate_missions(
                    site_label, boundary_text, bases_text, output_folder,
                    max_flight_time_min=flight_time_min, drone_speed_mps=drone_speed_mps, log=log,
                )
            if info is not None:
                info.update(wind_mps=wind_mps, wind_label=wind_label)
            if result["ok"]:
                current_files = {m["path"] for m in result["missions"] if m["path"] is not None}
                for old_file in output_folder.glob("*.waypoints"):
                    if old_file not in current_files:
                        old_file.unlink()
    except (OSError, ValueError) as exc:
        result = {"ok": False, "error": str(exc)}

    log_box.empty()
    st.session_state.plan_config = plan_config
    st.session_state.energy = info
    st.session_state.result = result
    st.session_state.log_lines = log_lines
    st.session_state.result_generated_at = datetime.now()
    st.session_state.result_site_label = site_label

tab_results, tab_coords = st.tabs(["Generated Missions", "Find Coordinates"])

with tab_results:
    result = st.session_state.result

    if result is None:
        st.info('Configure the site on the left, then click "Launch".')
    elif not result["ok"]:
        st.error(result["error"])
        for warning in result.get("warnings", []):
            st.warning(warning)
        with st.expander("Run log"):
            st.text("\n".join(st.session_state.log_lines))
    else:
        missions = result["missions"]

        zones = result.get("zone_status", [])
        if zones:
            blocked = sum(bool(zone["reason"]) for zone in zones)
            coverage = f"{len(zones) - blocked} reachable · {blocked} blocked zone(s)"
            if blocked:
                st.warning(coverage)
            else:
                st.success(coverage)
        else:
            st.success(
                f"{len(missions)} mission(s) generated over {result['buildings_found']} "
                f"building(s) ({result['clusters']} cluster(s)) -- "
                f"{result['total_distance_m'] / 1000:.2f} km total"
            )

        st.subheader("Summary")
        energy = st.session_state.get("energy")
        if missions:
            longest_m = max(m["length_m"] for m in missions)
            time_min = longest_m / result["drone_speed_mps"] / 60
            distance_col, time_col, count_col = st.columns(3)
            distance_col.metric("Longest mission", f"{longest_m / 1000:.2f} km")
            time_col.metric("Estimated duration at cruise", f"{time_min:.1f} min")
            count_col.metric("Missions", len(missions))
            if not zones:
                st.caption(f"Round-trip distance budget: {result['max_mission_distance_m'] / 1000:.2f} km")
        else:
            st.info("No mission fits the round-trip budget at these settings. The map shows the blocked zones.")
        if energy is not None:
            for w in energy.get("warnings", []):
                st.warning(w)
            pcts = list(mission_battery_pct(result, energy).values())
            if pcts:
                st.info(f"Highest planned battery use: {max(pcts):.1f}% of full charge "
                        f"with wind set to {energy['wind_mps']:.1f} m/s from {energy['wind_label']}. "
                        "Usable budget: 80%.")
        summary_text = build_summary_text(
            result, st.session_state.result_site_label, st.session_state.result_generated_at, energy
        )
        st.text(summary_text)
        st.download_button(
            "Download summary (.txt)",
            summary_text,
            file_name=f"{result['site_id']}_summary.txt",
            mime="text/plain",
        )

        with st.expander("Run log"):
            st.text("\n".join(st.session_state.log_lines))

        st.subheader("Map")
        if zones:
            st.caption("Green zones fit the round trip. Red zones exceed the budget. Hover over a zone for details.")
        st_folium(result["site_map"], width=None, height=600, returned_objects=[])

        blocked_zones = [zone for zone in zones if zone["reason"]]
        if blocked_zones:
            with st.expander("Why these zones are blocked"):
                for zone in blocked_zones:
                    st.write(f"Zone {zone['index'] + 1} · Base {zone['base']} · "
                             f"{zone['length_m'] / 1000:.2f} km round trip · {zone['reason']}")

        map_html = result["site_map"].get_root().render()
        st.download_button(
            "Download map (.html)",
            map_html,
            file_name=f"{result['site_id']}_equal_zones_map.html",
            mime="text/html",
        )

        st.subheader("Generated missions")

        pct = mission_battery_pct(result, st.session_state.get("energy"))
        for m in missions:
            cols = st.columns([4, 1])
            with cols[0]:
                batt = ""
                if pct.get(id(m)) is not None:
                    batt = f", **{pct[id(m)]:.1f} % of battery**" + (" ⚠️" if pct[id(m)] > 80 else "")
                st.write(
                    f"**Base {m['base']}, mission {m['local_i']}** -- "
                    f"{m['length_m'] / 1000:.2f} km, {m['building_count']} building(s), "
                    f"{m['waypoint_count']} waypoints{batt}"
                )
            with cols[1]:
                if m["path"] is not None and m["path"].exists():
                    st.download_button(
                        "Download",
                        m["path"].read_bytes(),
                        file_name=m["path"].name,
                        key=f"dl_{m['base']}_{m['local_i']}",
                    )
                else:
                    st.caption("Nothing to export (fewer than 2 waypoints)")

@st.fragment
def coordinate_picker():
    """
    Everything in the "Find Coordinates" tab, isolated in its own
    fragment: st_folium reports every pan/zoom/click back to Streamlit,
    and without this, each one would rerun the *entire* app script --
    which resets the page's scroll position, so zooming the map looked
    like the whole page kept reloading and jumping back to the top.
    Inside a fragment, st.rerun() only re-executes this function, not the
    whole app, so the rest of the page stays put. The one exception is
    "Validate": it has to reach the sidebar's text fields, which live
    outside this fragment, so that one explicitly asks for a full-app
    rerun (scope="app") instead of the fragment-only default.
    """
    search_cols = st.columns([4, 1])
    with search_cols[0]:
        place_query = st.text_input(
            "Search for a place",
            key="place_query",
            placeholder="E.g.: UWC, University of the Western Cape",
            label_visibility="collapsed",
        )
    with search_cols[1]:
        do_search = st.button("Search", use_container_width=True)

    if do_search and place_query.strip():
        try:
            query = place_query.strip()
            if query.casefold() in rpez.CPUT_SITE_NAMES:
                found_lat, found_lon = rpez.get_polygon_center(rpez.parse_boundary_points(rpez.BOUNDARY_TEXT))
            else:
                found_lat, found_lon = ox.geocode(query)
            st.session_state.coord_center = (found_lat, found_lon)
            st.session_state.coord_zoom = 16
            st.session_state.search_pin = (found_lat, found_lon, place_query.strip())

            # Most-recent-first, no duplicate labels, capped so the row of
            # buttons below stays short -- re-searching something already in
            # here just moves it back to the front instead of duplicating it.
            history = [
                e for e in st.session_state.search_history
                if e[0].lower() != place_query.strip().lower()
            ]
            history.insert(0, (place_query.strip(), found_lat, found_lon))
            st.session_state.search_history = history[:6]
        except Exception:
            st.error(
                f'Could not find "{place_query}". Try the full, official name '
                "(e.g. \"Cape Peninsula University of Technology\" rather than "
                '"CPUT"), ideally with a city or country (e.g. "..., Cape Town").'
            )

    if st.session_state.search_history:
        st.caption("Recent searches (click to jump back):")
        hist_cols = st.columns(len(st.session_state.search_history))
        for col, (hist_label, hist_lat, hist_lon) in zip(hist_cols, st.session_state.search_history):
            with col:
                if st.button(hist_label, key=f"hist_{hist_label}", use_container_width=True):
                    st.session_state.coord_center = (hist_lat, hist_lon)
                    st.session_state.coord_zoom = 16
                    st.session_state.search_pin = (hist_lat, hist_lon, hist_label)
                    st.rerun()

    if st.session_state.search_pin:
        _pin_lat, _pin_lon, pin_label = st.session_state.search_pin
        st.caption(f'📍 Found "{pin_label}" -- green marker on the map.')

    st.radio(
        "I'm placing:",
        ["Site boundary", "Drone base(s)"],
        key="pick_mode",
        horizontal=True,
    )

    active_key = (
        "pending_boundary_points" if st.session_state.pick_mode == "Site boundary"
        else "pending_base_points"
    )

    action_cols = st.columns(3)
    with action_cols[0]:
        if st.button("Undo last point", use_container_width=True,
                      disabled=not st.session_state[active_key]):
            st.session_state[active_key].pop()
            st.rerun()
    with action_cols[1]:
        if st.button("Start over", use_container_width=True,
                      disabled=not st.session_state[active_key]):
            st.session_state[active_key] = []
            st.rerun()
    with action_cols[2]:
        min_needed = 3 if active_key == "pending_boundary_points" else 1
        if st.button(
            f"Validate ({len(st.session_state[active_key])} point(s))",
            use_container_width=True, type="primary",
            disabled=len(st.session_state[active_key]) < min_needed,
        ):
            text = "\n".join(
                f"Latitude: {lat:.7f}\nLongitude: {lon:.7f}"
                for lat, lon in st.session_state[active_key]
            )
            if active_key == "pending_boundary_points":
                st.session_state["pending_boundary_text"] = text
            else:
                st.session_state["pending_bases_text"] = text
            st.session_state[active_key] = []
            st.rerun(scope="app")

    coord_map = folium.Map(
        location=st.session_state.coord_center,
        zoom_start=st.session_state.coord_zoom,
        tiles=None,
    )
    # Two backgrounds to choose from (top-right): street map and satellite
    folium.TileLayer("OpenStreetMap", name="Street map (OSM)").add_to(coord_map)
    folium.TileLayer(
        tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
        attr="Tiles &copy; Esri",
        name="Satellite (Esri)",
        max_zoom=19,
    ).add_to(coord_map)
    folium.LayerControl(position="topright").add_to(coord_map)
    folium.LatLngPopup().add_to(coord_map)

    if st.session_state.search_pin:
        pin_lat, pin_lon, pin_label = st.session_state.search_pin
        folium.Marker(
            location=[pin_lat, pin_lon],
            icon=folium.Icon(color="green", icon="flag"),
            tooltip=f'Search result: "{pin_label}"',
            popup=f'"{pin_label}"',
        ).add_to(coord_map)

    boundary_pts = st.session_state.pending_boundary_points
    for i, (lat, lon) in enumerate(boundary_pts, start=1):
        folium.Marker(
            location=[lat, lon],
            icon=folium.DivIcon(html=(
                f'<div style="background:#d33;color:white;border-radius:50%;'
                f'width:22px;height:22px;text-align:center;line-height:22px;'
                f'font-weight:bold;border:2px solid white;">{i}</div>'
            )),
        ).add_to(coord_map)
    if len(boundary_pts) >= 2:
        line = boundary_pts + ([boundary_pts[0]] if len(boundary_pts) >= 3 else [])
        folium.PolyLine(line, color="red", weight=3).add_to(coord_map)

    for i, (lat, lon) in enumerate(st.session_state.pending_base_points, start=1):
        folium.Marker(
            location=[lat, lon],
            icon=folium.Icon(color="blue", icon="home"),
            tooltip=f"Base {i}",
        ).add_to(coord_map)

    # st_folium's underlying iframe briefly collapses to 0px tall while it
    # redraws whenever the map's markers change (e.g. adding a numbered
    # point) -- without a fixed-height wrapper, that momentary collapse
    # shifts the whole page's layout and yanks the scroll position along
    # with it. A fixed-height container absorbs that collapse: its own
    # height never changes, so nothing outside it has to reflow.
    with st.container(height=520):
        map_state = st_folium(
            coord_map, width=None, height=500,
            returned_objects=["last_clicked", "center", "zoom"], key="coord_picker",
        )

    if map_state:
        if map_state.get("center"):
            st.session_state.coord_center = (map_state["center"]["lat"], map_state["center"]["lng"])
        if map_state.get("zoom"):
            st.session_state.coord_zoom = map_state["zoom"]

        last_clicked = map_state.get("last_clicked")
        if last_clicked:
            fingerprint = (round(last_clicked["lat"], 9), round(last_clicked["lng"], 9))
            if fingerprint != st.session_state.last_processed_click:
                st.session_state.last_processed_click = fingerprint
                st.session_state[active_key].append((last_clicked["lat"], last_clicked["lng"]))
                st.rerun()

    st.caption(
        f"{len(st.session_state.pending_boundary_points)} boundary point(s), "
        f"{len(st.session_state.pending_base_points)} base(s) pending."
    )


with tab_coords:
    st.write(
        "Search for a place by name to centre the map on it, choose what "
        "you're placing, then click directly on the map: each click adds "
        "a point and connects it to the previous ones. Once the boundary "
        '(or base) looks right, click "Validate" to send it into the '
        "matching field on the left -- no copy-pasting."
    )
    coordinate_picker()
