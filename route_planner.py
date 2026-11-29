"""
Equal-Zone Building-Perimeter Patrol Route Planner
=====================================================

Same idea as route_planner_buildings.py -- circle every building (or
cluster of buildings close enough to merge) instead of following the
site's paths -- but with a different way of splitting the patrol into
separate battery missions.

route_planner_buildings.py built one big tree connecting every building,
then cut and re-merged pieces of it to fit the battery budget. That works,
but two things about it were unsatisfying:
  - Mission sizes came out very uneven: some missions packed close to the
    battery limit, others ended up circling just one building, because a
    mission's size depended on wherever the tree happened to get cut, not
    on how much budget was actually left.
  - On a large site (hundreds of buildings) the extra pass added to fix
    that unevenness was too slow to be practical.

This script fills each mission close to the battery budget before
starting the next one, instead of leaving that to chance:

  1. Start a new mission at whichever unassigned building is nearest the
     base.
  2. Keep adding whichever unassigned building is nearest to anything
     already in the mission, as long as doing so (its own perimeter, the
     connector to reach it, flown there and back) still fits the
     remaining budget.
  3. The moment the next-nearest candidate would go over budget, that
     mission is done -- it's as full as it can get -- and a new one
     starts.

A connector to a candidate building is rejected if it cuts through a
different building; the next-nearest already-included building is tried
instead, and if every one of them is blocked, that candidate is left for
a later mission rather than forcing a bad connector.

Growing missions this way (instead of building one global tree and
splitting it afterwards) also scales better: each building only ever
needs comparing against whichever mission is currently being grown, not
against every other mission.

Trade-off, same as before: the route circles buildings directly and does
not follow the site's actual paths/roads. Transit between the base and a
mission's buildings is a straight line, assumed to climb above roof
height first (standard practice for a real drone mission) rather than
routed around buildings horizontally.
"""

from pathlib import Path
import math
import re
import webbrowser

import folium
import osmnx as ox
import pyproj
from shapely.geometry import Polygon, LineString, Point, box
from shapely.ops import unary_union, nearest_points, substring
from shapely.strtree import STRtree


def parse_latlon_points(text, min_points, label):
    """
    Turn pasted "Latitude: X" / "Longitude: Y" text -- any spacing or line
    breaks, straight off a map click -- into the list of (lat, lon)
    tuples the rest of the program expects. Order only matters between
    the two labels' own sequences: the first "Latitude:" pairs with the
    first "Longitude:", and so on.
    """
    lats = [float(v) for v in re.findall(r"Latitude:\s*(-?\d+\.?\d*)", text, re.IGNORECASE)]
    lons = [float(v) for v in re.findall(r"Longitude:\s*(-?\d+\.?\d*)", text, re.IGNORECASE)]

    if len(lats) != len(lons):
        raise ValueError(
            f"Found {len(lats)} 'Latitude:' value(s) but {len(lons)} 'Longitude:' value(s) "
            f"in {label} -- check that every pasted point has both."
        )

    if len(lats) < min_points:
        raise ValueError(
            f"Only {len(lats)} point(s) found in {label} -- need at least {min_points}."
        )

    return list(zip(lats, lons))


def parse_boundary_points(text):
    return parse_latlon_points(text, min_points=3, label="BOUNDARY_TEXT")


def parse_base_points(text):
    return parse_latlon_points(text, min_points=1, label="BASES_TEXT")


# ============================================================
# SITE CONFIGURATION
# CHANGE ONLY WHEN USING ANOTHER SITE
# ============================================================

SITE_LABEL = "Cape Peninsula University of Technology"
CPUT_SITE_NAMES = {"cput", "cput bellville", "cput bellville campus", SITE_LABEL.casefold(),
                   f"{SITE_LABEL} (Bellville Campus)".casefold()}
CPUT_BUILDINGS_FILE = Path(__file__).resolve().parent / "cache" / "cput_bellville_buildings.osm.gz"
# Longitude/latitude limits of the bundled OpenStreetMap extract.
CPUT_BUILDINGS_AREA = box(18.632, -33.9385, 18.652, -33.9255)

# The reliable, always-works method: paste coordinates straight off a
# map click, "Latitude:" / "Longitude:" labels and all -- no need to
# convert anything to plain numbers by hand. Go clockwise starting from
# the top-left corner: top-left, top-right, bottom-right, bottom-left
# (then it closes itself back to top-left). This is the default because
# most real sites (private facilities, most university campuses outside
# a handful of well-mapped ones) simply aren't drawn as a boundary on
# OpenStreetMap -- only try leaving this blank (see below) for a
# specific site you already know is one of the well-mapped ones.
BOUNDARY_TEXT = """
Latitude: -33.9290
Longitude: 18.6358
Latitude: -33.9301
Longitude: 18.6474
Latitude: -33.9347
Longitude: 18.6476
Latitude: -33.9359
Longitude: 18.6380
"""

# Leave BOUNDARY_TEXT empty ("") instead, as an opt-in, to look SITE_LABEL
# up automatically on OpenStreetMap rather than pasting coordinates --
# only works when OSM happens to have that exact place mapped with its
# own boundary, which is the exception, not the rule (most searches
# return nothing usable, or only a single building/address point --
# resolve_site_boundary() checks for that and refuses a match that's
# implausibly small rather than silently using it). Whenever
# BOUNDARY_TEXT has content, as it does by default above, it always wins
# over the automatic lookup.

# One or more launch/recharge bases -- like a real "drone-in-a-box"
# network, each covers whichever buildings are nearest to it (a Voronoi
# / nearest-base split), so a large site can use several bases instead of
# forcing every mission to transit from one central point. Click on the
# map to read off coordinates for a candidate spot, same as for
# BOUNDARY_TEXT -- one "Latitude:"/"Longitude:" pair per base, as many as
# you want (at least one).
BASES_TEXT = """
Latitude: -33.9319
Longitude: 18.6433
"""

BASE_POINTS = parse_base_points(BASES_TEXT)

BUILDING_CLEARANCE_M = 4   # minimum distance the route keeps from every
                            # building; buildings whose clearance zones
                            # overlap are treated as one cluster

MIN_AUTO_BOUNDARY_AREA_M2 = 20000   # ~2 hectares -- an automatic OSM
                                      # boundary lookup (see
                                      # resolve_site_boundary()) that
                                      # comes back smaller than this is
                                      # rejected as almost certainly a
                                      # single building or address point,
                                      # not a real site

NEIGHBORHOOD_GAP_M = 30       # buildings within this many metres of each
                                # other (edge to edge) can be linked into
                                # one natural group -- a mission always
                                # takes every building of a group
                                # together, never just one from the
                                # middle of it while its immediate
                                # neighbours go to a different, distant
                                # mission

NEIGHBORHOOD_MAX_EXTENT_M = 150   # a group of linked buildings stops
                                    # growing once its own bounding box
                                    # would exceed this many metres
                                    # across -- without this cap, a
                                    # fairly evenly-spaced site (a
                                    # campus, an industrial estate) would
                                    # chain every building into one giant
                                    # "group" through a string of short
                                    # gaps, spanning the whole site


# ============================================================
# MISSION CONFIGURATION
# One drone cannot fly the whole patrol on one battery -- these settings
# decide how big each round-trip mission is allowed to grow.
# ============================================================

DRONE_SPEED_MPS = 3.0             # cruise speed used to plan each
                                    # mission's round-trip range
MAX_FLIGHT_TIME_MIN = 20          # default rated flight endurance, in
                                    # minutes -- only used when no value is
                                    # passed to generate_missions() (e.g.
                                    # running this file directly, or the
                                    # app's flight-time field left at
                                    # default); the app lets this be
                                    # overridden per drone, since a rated
                                    # endurance of 20 minutes is typical of
                                    # small quadcopters but far from
                                    # universal -- see generate_missions()
FLIGHT_TIME_SAFETY_MARGIN = 0.8   # fraction of rated endurance actually
                                    # planned for -- the rest is reserved
                                    # for the return and landing, never
                                    # planned down to a flat battery


# ============================================================
# WAYPOINT CONFIGURATION
# ArduPilot only needs the points where the flight path actually turns --
# these settings decide how many of those get kept.
# ============================================================

WAYPOINT_SIMPLIFY_TOLERANCE_M = 3   # max. allowed deviation from the true
                                      # flown path, in metres, for the
                                      # distance-based (Douglas-Peucker) pass
MIN_TURN_ANGLE_DEG = 25              # any point where the path bends by at
                                      # least this many degrees keeps a
                                      # waypoint regardless of the distance
                                      # test -- a tight corner can have a
                                      # small sagitta and still be a real
                                      # turn a drone must not cut across

DRONE_ALTITUDE_M = 25   # flight altitude written into each mission file

MAV_CMD_NAV_WAYPOINT = 16
MAV_CMD_NAV_TAKEOFF = 22
MAV_CMD_NAV_RETURN_TO_LAUNCH = 20


# ============================================================
# AUTOMATIC OUTPUT NAMES
# Do not change this section
# ============================================================

SITE_ID = re.sub(r"[^a-z0-9]+", "_", SITE_LABEL.lower()).strip("_")

OUTPUT_FOLDER = Path("output")
OUTPUT_MAP = OUTPUT_FOLDER / f"{SITE_ID}_equal_zones_map.html"


# ============================================================
# HELPER FUNCTIONS -- SITE / BUILDINGS
# ============================================================

def get_polygon_center(boundary_points):
    """Calculate approximate centre of the selected site boundary."""
    avg_lat = sum(point[0] for point in boundary_points) / len(boundary_points)
    avg_lon = sum(point[1] for point in boundary_points) / len(boundary_points)

    return avg_lat, avg_lon


def create_osm_polygon(boundary_points):
    """
    Shapely uses longitude, latitude order.
    User provides latitude, longitude.
    """
    lon_lat_points = [(lon, lat) for lat, lon in boundary_points]

    return Polygon(lon_lat_points)


def resolve_site_boundary(site_label, boundary_text):
    """
    Decides where the site boundary comes from -- BOUNDARY_TEXT if it has
    content (an explicit manual override, always wins), otherwise an
    automatic OpenStreetMap lookup of site_label itself, the same way
    searching that name on openstreetmap.org would find it, whenever OSM
    already has that place mapped with its own boundary (most
    universities, hospitals, parks, industrial estates carry one).

    Not every real site has one, though -- a private facility or a name
    too ambiguous to geocode won't resolve -- so this raises ValueError
    when the automatic lookup comes back empty or isn't a usable polygon,
    for the caller to report clearly rather than guessing at a fallback
    shape.

    Returns (boundary_points, site_polygon): boundary_points as a list of
    (lat, lon) tuples (for the map/printouts), site_polygon as the
    matching Shapely Polygon in (lon, lat) order.
    """
    if boundary_text.strip():
        boundary_points = parse_boundary_points(boundary_text)
        return boundary_points, create_osm_polygon(boundary_points)

    gdf = ox.geocode_to_gdf(site_label)
    if gdf.empty:
        raise ValueError(f'OpenStreetMap has no boundary for "{site_label}".')

    geom = gdf.geometry.iloc[0]
    if geom.geom_type == "MultiPolygon":
        geom = max(geom.geoms, key=lambda g: g.area)

    if geom.geom_type != "Polygon":
        raise ValueError(
            f'OpenStreetMap\'s match for "{site_label}" isn\'t an area boundary '
            f"(got a {geom.geom_type})."
        )

    projected_geom, _crs = ox.projection.project_geometry(geom)
    if projected_geom.area < MIN_AUTO_BOUNDARY_AREA_M2:
        raise ValueError(
            f'OpenStreetMap\'s match for "{site_label}" is only about '
            f"{projected_geom.area:.0f} m² -- too small to be the actual site "
            "(likely a single building or address point that happens to share the "
            "name, not the whole grounds)."
        )

    boundary_points = [(lat, lon) for lon, lat in geom.exterior.coords]
    return boundary_points, geom


def merge_building_blobs(building_polys, clearance_m):
    """
    Buffer every building outward by clearance_m and union the results.
    Buildings close enough for their buffers to overlap merge into one
    combined outline -- a dense block of buildings gets a single loop
    around the whole block instead of several small loops that would
    cross each other in the gaps between buildings.

    Returns a list of Polygons, one per resulting cluster.
    """
    buffered = [poly.buffer(clearance_m) for poly in building_polys if poly is not None and not poly.is_empty]
    if not buffered:
        return []

    merged = unary_union(buffered)
    if merged.is_empty:
        return []

    if merged.geom_type == "Polygon":
        return [merged]

    if hasattr(merged, "geoms"):
        return [geom for geom in merged.geoms if geom.geom_type == "Polygon"]

    return []


# ============================================================
# HELPER FUNCTIONS -- FLIGHT PATH ALONG A BLOB'S RING
# ============================================================

def loop_from_point(blob, entry_point):
    """
    Coordinates that walk all the way around blob's exterior, starting
    and ending at entry_point (which must already lie on that exterior).
    """
    ring_line = LineString(list(blob.exterior.coords))
    d = ring_line.project(entry_point)

    part1 = substring(ring_line, d, ring_line.length)
    part2 = substring(ring_line, 0, d)

    return list(part1.coords) + list(part2.coords)[1:]


def arc_from_point(blob, start_point, end_point):
    """
    Coordinates walking along blob's exterior from start_point to
    end_point (both assumed to already lie on it), wrapping past the seam
    if needed. Used after loop_from_point has already covered the entire
    ring once, to continue from the point re-entered (start_point) to
    wherever the route needs to leave from (end_point) -- still entirely
    on the safe buffered boundary, never a straight cut through the
    building itself.
    """
    ring_line = LineString(list(blob.exterior.coords))
    d1 = ring_line.project(start_point)
    d2 = ring_line.project(end_point)

    if d2 >= d1:
        return list(substring(ring_line, d1, d2).coords)

    part1 = substring(ring_line, d1, ring_line.length)
    part2 = substring(ring_line, 0, d2)
    return list(part1.coords) + list(part2.coords)[1:]


def visit_subtree(blobs, children, visited, node, entry):
    """
    Depth-first walk of node's subtree: fly its entire perimeter once,
    take a there-and-back side trip to each not-yet-visited child blob
    along the way, then return to entry -- so this always starts and
    ends at the same point, which is what lets a caller chain several of
    these (or a side trip into one) back to back.

    Marks nodes as visited as it goes; returns a flat list of (x, y)
    coordinates in the blobs' projected CRS.
    """
    coords = [(entry.x, entry.y)]
    coords.extend(loop_from_point(blobs[node], entry)[1:])

    for neighbor, p_here, p_there in children[node]:
        if neighbor in visited:
            continue
        visited.add(neighbor)

        coords.extend(arc_from_point(blobs[node], entry, p_here)[1:])
        coords.append((p_there.x, p_there.y))
        coords.extend(visit_subtree(blobs, children, visited, neighbor, p_there)[1:])
        coords.append((p_here.x, p_here.y))
        coords.extend(arc_from_point(blobs[node], p_here, entry)[1:])

    return coords


# ============================================================
# HELPER FUNCTIONS -- ZONE-FILLING MISSION BUILDER
# ============================================================

def build_neighborhoods(blobs, neighborhood_gap_m, max_extent_m):
    """
    Group blobs into natural "neighborhoods": start from the graph where
    two blobs are linked whenever they sit within neighborhood_gap_m of
    each other (edge to edge), and merge linked blobs together -- but
    only while the resulting group's own bounding box stays within
    max_extent_m across. Without that cap, a fairly uniform grid of
    buildings (a campus, an industrial estate) chains together through a
    string of short gaps into one "neighborhood" spanning the whole site,
    which defeats the purpose -- the point is to keep a genuinely tight,
    compact cluster together, not to link every building to every other
    building transitively. Links are tried shortest-first, so the
    tightest local groups form before the cap has a chance to block them.

    A building far from everything else becomes a neighborhood of one.

    grow_initial_missions() and improve_assignment() both work in terms
    of whole neighborhoods rather than individual blobs, so a group like
    this always ends up on the same mission together -- never split with
    one member peeled off toward a different, distant mission while its
    immediate neighbours stay behind.

    Returns a list of sets of blob indices.
    """
    n = len(blobs)
    if n == 0:
        return []

    exteriors = [blobs[i].exterior for i in range(n)]
    tree = STRtree(exteriors)

    parent = list(range(n))
    group_bounds = [blobs[i].bounds for i in range(n)]  # (minx, miny, maxx, maxy)

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def combined_bounds(b1, b2):
        return (min(b1[0], b2[0]), min(b1[1], b2[1]), max(b1[2], b2[2]), max(b1[3], b2[3]))

    def bounds_diagonal(b):
        return math.hypot(b[2] - b[0], b[3] - b[1])

    edges = []
    for i in range(n):
        nearby = tree.query(exteriors[i].buffer(neighborhood_gap_m))
        for j in nearby:
            j = int(j)
            if j <= i:
                continue
            d = exteriors[i].distance(exteriors[j])
            if d <= neighborhood_gap_m:
                edges.append((d, i, j))
    edges.sort(key=lambda edge: edge[0])

    for _dist, i, j in edges:
        ri, rj = find(i), find(j)
        if ri == rj:
            continue

        merged_bounds = combined_bounds(group_bounds[ri], group_bounds[rj])
        if bounds_diagonal(merged_bounds) > max_extent_m:
            continue

        parent[ri] = rj
        group_bounds[rj] = merged_bounds

    groups = {}
    for i in range(n):
        root = find(i)
        groups.setdefault(root, set()).add(i)

    return list(groups.values())


def find_best_connection(blob_idx, mission_nodes, blobs, tree):
    """
    Nearest point on any blob already in the mission to blob_idx, skipping
    any mission member whose straight connector to blob_idx would cut
    through a different building. Tries the nearest mission member first;
    returns None if every one of them is blocked (blob_idx is left for a
    later mission rather than forcing a bad connector).
    """
    candidates = []
    for parent in mission_nodes:
        point_parent, point_candidate = nearest_points(blobs[parent].exterior, blobs[blob_idx].exterior)
        dist = point_parent.distance(point_candidate)
        candidates.append((dist, parent, point_parent, point_candidate))

    candidates.sort(key=lambda candidate: candidate[0])

    for dist, parent, point_parent, point_candidate in candidates:
        connector = LineString([point_parent, point_candidate])
        nearby = {int(k) for k in tree.query(connector)} - {parent, blob_idx}
        if not any(connector.crosses(blobs[k]) for k in nearby):
            return dist, parent, point_parent, point_candidate

    return None


def _neighborhood_addition_cost(group, mission_nodes, blobs, tree, centroids, loop_lengths):
    """
    Simulates connecting every blob in group (a whole neighborhood, see
    build_neighborhoods()) into a mission that already has mission_nodes
    in it -- same nearest-already-included-member rule as a single
    connection, just walked across the whole group as one attempt so it
    can be costed and accepted/rejected together, instead of one blob at
    a time.

    Returns (internal_edge_added, loop_added, ring_revisit_added,
    additions, unreachable):
      - additions: ordered list of (blob_index, parent_index) that could
        be connected.
      - unreachable: any blob in group that had no valid connector to
        anything else (including other members of this same group
        already placed) -- rare (some other building physically sits
        between two otherwise-close blobs), left for a later mission on
        its own rather than silently dropped or forced through a bad
        connector.
    """
    working_nodes = set(mission_nodes)
    remaining = set(group)
    internal_edge_added = 0.0
    loop_added = 0.0
    ring_revisit_added = 0.0
    additions = []

    progressed = True
    while remaining and progressed:
        progressed = False
        for candidate in sorted(
            remaining,
            key=lambda i: min(centroids[i].distance(centroids[p]) for p in working_nodes)
        ):
            connection = find_best_connection(candidate, working_nodes, blobs, tree)
            if connection is None:
                continue

            dist, parent, _point_parent, _point_candidate = connection
            internal_edge_added += dist
            loop_added += loop_lengths[candidate]
            ring_revisit_added += loop_lengths[parent]
            additions.append((candidate, parent))
            working_nodes.add(candidate)
            remaining.discard(candidate)
            progressed = True
            break

    return internal_edge_added, loop_added, ring_revisit_added, additions, remaining


def grow_initial_missions(blobs, start_point, max_mission_distance_m, neighborhoods):
    """
    Greedy growth pass, working in whole neighborhoods (see
    build_neighborhoods()) instead of individual blobs: a mission always
    takes every blob of a neighborhood together, or leaves the whole
    neighborhood for a later mission -- never just one blob peeled off
    the middle of a tight group while its immediate neighbours end up
    somewhere else. Starts a new mission at whichever unassigned
    neighborhood is nearest the base, then keeps adding whichever
    unassigned neighborhood is nearest to anything already in it, as long
    as doing so still fits max_mission_distance_m (the true, physical
    round-trip limit -- transit to/from start_point counts against it
    exactly like everything else, because a drone that cannot make it
    back to base on one battery cannot fly the mission at all).

    neighborhoods may grow a little during this pass: on the rare
    occasion a blob can't be connected to anything else in its own
    neighborhood (blocked by some other building), it's split off as its
    own one-blob neighborhood instead of being dropped, so it still gets
    a fair shot at joining a later mission.

    Only decides *membership* -- which blobs end up in which mission --
    not the actual flight path; see improve_assignment() for the pass
    that follows this one, and build_mission_coords() for turning a
    final membership set into real coordinates.

    Returns a list of sets of blob indices, one set per mission.
    """
    n = len(blobs)
    exteriors = [blobs[i].exterior for i in range(n)]
    tree = STRtree(exteriors)
    centroids = [blobs[i].centroid for i in range(n)]
    loop_lengths = [exteriors[i].length for i in range(n)]

    neighborhood_centroids = [
        Point(
            sum(centroids[i].x for i in group) / len(group),
            sum(centroids[i].y for i in group) / len(group),
        )
        for group in neighborhoods
    ]

    def requeue(blob_indices):
        """Split off stray unreachable blobs as their own neighborhoods."""
        for i in blob_indices:
            neighborhoods.append({i})
            neighborhood_centroids.append(centroids[i])
            unassigned.add(len(neighborhoods) - 1)

    unassigned = set(range(len(neighborhoods)))
    mission_sets = []

    while unassigned:
        seed_k = min(
            unassigned,
            key=lambda k: min(start_point.distance(exteriors[i]) for i in neighborhoods[k])
        )
        unassigned.discard(seed_k)
        seed_group = neighborhoods[seed_k]

        seed_blob = min(seed_group, key=lambda i: start_point.distance(exteriors[i]))
        mission_nodes = {seed_blob}
        transit_dist = start_point.distance(exteriors[seed_blob])
        internal_edge_total = 0.0
        loop_total = loop_lengths[seed_blob]
        ring_revisit_total = 0.0

        rest_of_seed = seed_group - {seed_blob}
        if rest_of_seed:
            edge_add, loop_add, revisit_add, additions, unreachable = _neighborhood_addition_cost(
                rest_of_seed, mission_nodes, blobs, tree, centroids, loop_lengths
            )
            for candidate, _parent in additions:
                mission_nodes.add(candidate)
            internal_edge_total += edge_add
            loop_total += loop_add
            ring_revisit_total += revisit_add
            if unreachable:
                requeue(unreachable)

        blocked_for_this_mission = set()

        while True:
            candidates = unassigned - blocked_for_this_mission
            if not candidates:
                break

            mission_centroid = Point(
                sum(centroids[i].x for i in mission_nodes) / len(mission_nodes),
                sum(centroids[i].y for i in mission_nodes) / len(mission_nodes),
            )
            candidate_k = min(
                candidates,
                key=lambda k: neighborhood_centroids[k].distance(mission_centroid)
            )
            group = neighborhoods[candidate_k]

            edge_add, loop_add, revisit_add, additions, unreachable = _neighborhood_addition_cost(
                group, mission_nodes, blobs, tree, centroids, loop_lengths
            )

            if not additions:
                blocked_for_this_mission.add(candidate_k)
                continue

            projected_total = (
                2 * (internal_edge_total + edge_add)
                + (loop_total + loop_add)
                + (ring_revisit_total + revisit_add)
                + 2 * transit_dist
            )

            if projected_total > max_mission_distance_m:
                break

            for candidate, _parent in additions:
                mission_nodes.add(candidate)
            internal_edge_total += edge_add
            loop_total += loop_add
            ring_revisit_total += revisit_add
            unassigned.discard(candidate_k)
            if unreachable:
                requeue(unreachable)

        mission_sets.append(mission_nodes)

    return mission_sets


def estimate_mission_distance(indices, blobs, start_point):
    """
    Quick estimate of a mission's total round-trip distance for a given
    set of blob indices, used only to decide whether a reassignment in
    improve_assignment() is worth trying -- not exact (it chains blobs by
    nearest-centroid order rather than running the full building-avoiding
    connection search), but fast enough to check many candidate moves,
    and the final distance is always computed exactly afterwards by
    build_mission_coords().
    """
    if not indices:
        return 0.0

    indices = list(indices)
    loop_total = sum(blobs[i].exterior.length for i in indices)
    centroids = {i: blobs[i].centroid for i in indices}

    remaining = set(indices)
    current = min(remaining, key=lambda i: start_point.distance(blobs[i].exterior))
    transit_dist = start_point.distance(blobs[current].exterior)
    remaining.discard(current)

    chain_total = 0.0
    while remaining:
        nxt = min(remaining, key=lambda j: centroids[current].distance(centroids[j]))
        chain_total += centroids[current].distance(centroids[nxt])
        current = nxt
        remaining.discard(nxt)

    return loop_total + 2 * chain_total + 2 * transit_dist


def improve_assignment(mission_sets, blobs, neighborhoods, start_point, max_mission_distance_m, max_passes=5):
    """
    Local-search refinement after grow_initial_missions(): greedy growth
    can leave a neighborhood assigned to a distant, awkwardly-shaped
    mission even though a geographically nearer mission (from the same
    base) had room for it, simply because that nearer mission had already
    finished growing by the time this neighborhood would have been its
    next candidate.

    Moves happen a whole neighborhood (see build_neighborhoods()) at a
    time, never a single blob out of one -- a tight group of buildings
    that grow_initial_missions() kept together stays together here too,
    so a mission can never end up with one building peeled off the
    middle of a group while its immediate neighbours stay in a different
    mission.

    Every neighborhood is checked against every other mission's centroid;
    if some other mission is genuinely closer than the rest of its own,
    it's a candidate move -- tried closest-first, then the next-closest,
    and so on, until one actually fits: estimate_mission_distance's quick
    estimate is checked first to skip obviously-hopeless candidates
    cheaply, but a move is only ever committed once build_mission_coords
    has built its real, building-avoiding route and confirmed that exact
    distance still respects max_mission_distance_m -- the quick estimate
    alone runs a straight-line chain between centroids, which can
    undershoot the real distance once actual connectors have to detour
    around buildings, and the physical battery budget cannot be allowed
    to slip past on an optimistic guess.

    A neighborhood that is its *entire* mission (nothing left in it to be
    "close to") is always treated as worth moving if any other mission
    has room, and only stays on its own if every other mission is
    genuinely too full or too far -- otherwise a small group left over
    at the end of growth would keep its own long, wasteful mission
    forever just because it happened to be the last one placed, even
    sitting right next to a mission with room to spare. Repeats until a
    full pass makes no more moves, or max_passes is reached.
    """
    centroids = [blob.centroid for blob in blobs]
    exteriors = [blob.exterior for blob in blobs]
    tree = STRtree(exteriors)

    def mission_centroid(indices):
        xs = [centroids[i].x for i in indices]
        ys = [centroids[i].y for i in indices]
        return Point(sum(xs) / len(xs), sum(ys) / len(ys))

    def neighborhood_centroid(group):
        xs = [centroids[i].x for i in group]
        ys = [centroids[i].y for i in group]
        return Point(sum(xs) / len(xs), sum(ys) / len(ys))

    mission_sets = [set(s) for s in mission_sets]

    for _ in range(max_passes):
        moved_any = False
        mission_centroids = [mission_centroid(s) if s else None for s in mission_sets]

        owner_of = {}
        for mi, indices in enumerate(mission_sets):
            for i in indices:
                owner_of[i] = mi

        for group in neighborhoods:
            if len(group) < 1:
                continue

            owner = owner_of.get(next(iter(group)))
            if owner is None or not (group <= mission_sets[owner]):
                # Should not normally happen -- grow_initial_missions()
                # keeps a neighborhood whole -- but skip rather than
                # guess if it somehow ended up split.
                continue

            group_centroid = neighborhood_centroid(group)

            rest_of_own = mission_sets[owner] - group
            if rest_of_own:
                own_dist = group_centroid.distance(mission_centroid(rest_of_own))
            else:
                # This neighborhood *is* the whole mission -- there's
                # nothing of its own left to be close to, so it has
                # nothing to lose by checking every other mission,
                # closest first, for room instead of staying separate
                # by default.
                own_dist = math.inf

            alt_candidates = []
            for mj, other_indices in enumerate(mission_sets):
                if mj == owner or not other_indices:
                    continue
                alt_dist = group_centroid.distance(mission_centroids[mj])
                if alt_dist < own_dist:
                    alt_candidates.append((alt_dist, mj))
            alt_candidates.sort(key=lambda pair: pair[0])

            for _alt_dist, mj in alt_candidates:
                candidate_indices = mission_sets[mj] | group

                if estimate_mission_distance(candidate_indices, blobs, start_point) > max_mission_distance_m:
                    continue

                coords, count = build_mission_coords(candidate_indices, blobs, tree, start_point)
                if count < len(candidate_indices):
                    # build_mission_coords can silently leave out a blob it
                    # can't connect to anything else without cutting
                    # through a building (see its own docstring) -- fine
                    # when membership was already validated during
                    # growth, but this is a brand new, never-validated
                    # arrangement, so a merge that would quietly drop a
                    # building from the patrol is rejected outright rather
                    # than accepted with buildings missing.
                    continue

                exact_dist = LineString(coords).length if len(coords) > 1 else 0.0
                if exact_dist > max_mission_distance_m:
                    continue

                mission_sets[owner] -= group
                mission_sets[mj] |= group
                mission_centroids[owner] = mission_centroid(mission_sets[owner]) if mission_sets[owner] else None
                mission_centroids[mj] = mission_centroid(mission_sets[mj])
                for i in group:
                    owner_of[i] = mj
                moved_any = True
                break

        mission_sets = [s for s in mission_sets if s]
        if not moved_any:
            break

    return mission_sets


def build_mission_coords(indices, blobs, tree, start_point):
    """
    Given a fixed set of blob indices (membership already decided by
    grow_initial_missions()/improve_assignment()), connect them into a
    single tree -- same nearest-neighbour, building-avoiding connection
    rule as growth, just without a budget check since membership is
    already final -- and build the actual flight coordinates.

    Returns (coords, building_count).
    """
    indices = set(indices)
    centroids = {i: blobs[i].centroid for i in indices}

    seed = min(indices, key=lambda i: start_point.distance(blobs[i].exterior))
    mission_nodes = {seed}
    children = {seed: []}

    frontier_dist = {j: centroids[seed].distance(centroids[j]) for j in indices if j != seed}

    while frontier_dist:
        candidate = min(frontier_dist, key=frontier_dist.get)

        connection = find_best_connection(candidate, mission_nodes, blobs, tree)
        if connection is None:
            # Every current member is blocked from this one by some other
            # building -- leave it out rather than force a bad connector;
            # this should be rare since it was reachable during growth.
            del frontier_dist[candidate]
            continue

        _dist, parent, point_parent, point_candidate = connection
        mission_nodes.add(candidate)
        children[parent].append((candidate, point_parent, point_candidate))
        children[candidate] = []
        del frontier_dist[candidate]

        for j in frontier_dist:
            d = centroids[candidate].distance(centroids[j])
            if d < frontier_dist[j]:
                frontier_dist[j] = d

    seed_entry = nearest_points(start_point, blobs[seed].exterior)[1]
    visited = {seed}
    subtree_coords = visit_subtree(blobs, children, visited, seed, seed_entry)

    mission_coords = (
        [(start_point.x, start_point.y), (seed_entry.x, seed_entry.y)]
        + subtree_coords[1:]
        + [(start_point.x, start_point.y)]
    )
    return mission_coords, len(mission_nodes)


def build_zone_missions(
    blobs, start_point, max_mission_distance_m, neighborhood_gap_m, neighborhood_max_extent_m
):
    """
    Split the patrol into round-trip missions, each starting and ending
    at start_point: group blobs into natural neighborhoods
    (build_neighborhoods), grow missions greedily one whole neighborhood
    at a time (grow_initial_missions), fix up any neighborhood left in an
    awkward, distant mission when a nearer one had room
    (improve_assignment), then build the actual flight path for each
    final membership set (build_mission_coords).

    Working in whole neighborhoods rather than individual blobs is what
    keeps a tight group of buildings together on the same mission --
    never split with one of them peeled off toward a different, distant
    mission while its immediate neighbours stay behind.

    max_mission_distance_m is the true, physical round-trip limit: transit
    to/from start_point counts against it exactly like everything else,
    because a drone that cannot make it back to base on one battery cannot
    fly the mission at all, however that distance happens to be split
    between "getting there" and "touring". A zone far from its base will
    end up with less room left to tour once transit is paid for -- that's
    real physics, not something to work around by only counting part of
    the flight. Multiple bases (see BASES_TEXT) is the actual fix for a
    site where one base leaves distant zones with too little to work
    with: put a base nearer to them instead.

    Returns a list of (coords, building_count) per mission -- coords is a
    flat list of (x, y) points (in the blobs' projected CRS) starting and
    ending at start_point, building_count is how many buildings/clusters
    that mission covers.
    """
    n = len(blobs)
    if n == 0:
        return []

    neighborhoods = build_neighborhoods(blobs, neighborhood_gap_m, neighborhood_max_extent_m)
    mission_sets = grow_initial_missions(blobs, start_point, max_mission_distance_m, neighborhoods)
    mission_sets = improve_assignment(mission_sets, blobs, neighborhoods, start_point, max_mission_distance_m)

    exteriors = [blobs[i].exterior for i in range(n)]
    tree = STRtree(exteriors)

    return [build_mission_coords(s, blobs, tree, start_point) for s in mission_sets if s]


def assign_blobs_to_bases(blobs, base_points):
    """
    Nearest-base assignment (a Voronoi split): each blob goes to whichever
    base in base_points is closest to it. The standard, simplest way to
    divide territory between multiple depots -- each base ends up
    responsible for patrolling whatever's actually nearest to it.

    Returns a list of lists of blob indices, one list per base (same
    order as base_points).
    """
    territories = [[] for _ in base_points]

    for i, blob in enumerate(blobs):
        nearest_base = min(
            range(len(base_points)),
            key=lambda b: base_points[b].distance(blob.exterior)
        )
        territories[nearest_base].append(i)

    return territories


# ============================================================
# WAYPOINT REDUCTION
# ============================================================

def turn_angle_deg(p_prev, p_curr, p_next):
    """
    Angle between the incoming and outgoing segment at p_curr, in
    degrees: 0 = straight through, 180 = doubles straight back.
    """
    v1x, v1y = p_curr[0] - p_prev[0], p_curr[1] - p_prev[1]
    v2x, v2y = p_next[0] - p_curr[0], p_next[1] - p_curr[1]

    len1 = math.hypot(v1x, v1y)
    len2 = math.hypot(v2x, v2y)

    if len1 == 0 or len2 == 0:
        return 0.0

    cos_angle = (v1x * v2x + v1y * v2y) / (len1 * len2)
    cos_angle = max(-1.0, min(1.0, cos_angle))

    return math.degrees(math.acos(cos_angle))


def douglas_peucker_keep_indices(points, tolerance_m, start, end, keep):
    """
    Classic recursive Douglas-Peucker over indices into `points` (a
    projected/metric coordinate list): keeps the fewest points needed so
    the simplified line never strays more than tolerance_m from the
    original.
    """
    if end <= start + 1:
        keep.add(start)
        keep.add(end)
        return

    ax, ay = points[start]
    bx, by = points[end]
    dx, dy = bx - ax, by - ay
    seg_len_sq = dx * dx + dy * dy

    max_dist = -1.0
    max_idx = start

    for i in range(start + 1, end):
        px, py = points[i]

        if seg_len_sq == 0:
            dist = math.hypot(px - ax, py - ay)
        else:
            t = ((px - ax) * dx + (py - ay) * dy) / seg_len_sq
            proj_x, proj_y = ax + t * dx, ay + t * dy
            dist = math.hypot(px - proj_x, py - proj_y)

        if dist > max_dist:
            max_dist = dist
            max_idx = i

    if max_dist > tolerance_m:
        douglas_peucker_keep_indices(points, tolerance_m, start, max_idx, keep)
        douglas_peucker_keep_indices(points, tolerance_m, max_idx, end, keep)
    else:
        keep.add(start)
        keep.add(end)


def reduce_to_waypoints(points, tolerance_m, min_turn_angle_deg):
    """
    Reduce a dense list of (x, y) points down to just the ones needed to
    turn at. Two passes, combined:
      1. Douglas-Peucker (distance-based): drop a point if the simplified
         line still stays within tolerance_m of the original path.
      2. Turn-angle (angle-based): force-keep any point where the path
         bends by at least min_turn_angle_deg, regardless of what pass 1
         decided -- a tight-radius bend (rounding a building corner, for
         example) can have a small sagitta, so pass 1 alone would drop
         it, while still being a sharp turn a drone shouldn't cut across.

    Returns the reduced list of (x, y) points, in the same CRS as points.
    """
    if len(points) < 3:
        return list(points)

    keep = set()
    douglas_peucker_keep_indices(points, tolerance_m, 0, len(points) - 1, keep)

    sharp_turns = {
        i for i in range(1, len(points) - 1)
        if turn_angle_deg(points[i - 1], points[i], points[i + 1]) >= min_turn_angle_deg
    }

    keep_indices = sorted(keep | sharp_turns | {0, len(points) - 1})

    return [points[i] for i in keep_indices]


# ============================================================
# MISSION FILE EXPORT
# One file per mission, so each can be loaded into a ground station
# (Mission Planner / QGroundControl) and flown on its own, independently
# of every other mission.
# ============================================================

def bearing_deg(lat1, lon1, lat2, lon2):
    """Compass bearing in degrees (0-360, 0 = north) from point 1 to point 2."""
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    d_lambda = math.radians(lon2 - lon1)

    x = math.sin(d_lambda) * math.cos(phi2)
    y = (
        math.cos(phi1) * math.sin(phi2)
        - math.sin(phi1) * math.cos(phi2) * math.cos(d_lambda)
    )

    return (math.degrees(math.atan2(x, y)) + 360) % 360


def compute_headings(waypoints):
    """
    Bearing at each waypoint, aimed at the next one, so a fixed
    camera/gimbal faces the direction of travel. The last waypoint is
    already back at the mission's start point, so it just repeats the
    previous heading rather than aiming at itself.
    """
    n = len(waypoints)
    headings = []

    for i in range(n):
        if i == n - 1:
            headings.append(headings[-1] if headings else 0.0)
            continue

        lat1, lon1 = waypoints[i]
        lat2, lon2 = waypoints[i + 1]
        headings.append(bearing_deg(lat1, lon1, lat2, lon2))

    return headings


def export_qgc_waypoints(path, waypoints, headings, altitude_m):
    """
    Write a QGC WPL 110 mission file for a single mission: the first
    waypoint becomes the "home" record (item 0, not itself flown as a
    mission item), followed by an explicit takeoff command -- AUTO mode
    on ArduCopter needs one as the first real mission item to climb to
    altitude before it will follow the rest of the mission. Item 1 onward
    are the actual waypoints[1:] (never waypoints[0] again), followed by
    a return-to-launch command.

    Loadable directly into Mission Planner or QGroundControl -- the
    ground station software used to upload a mission to ArduPilot -- or
    via DroneKit/MAVSDK straight to a flight controller.
    """
    lines = ["QGC WPL 110"]

    home_lat, home_lon = waypoints[0]
    lines.append(
        f"0\t1\t0\t{MAV_CMD_NAV_WAYPOINT}\t0\t0\t0\t0\t"
        f"{home_lat:.7f}\t{home_lon:.7f}\t{altitude_m}\t1"
    )
    lines.append(
        f"1\t0\t3\t{MAV_CMD_NAV_TAKEOFF}\t0\t0\t0\t0\t"
        f"{home_lat:.7f}\t{home_lon:.7f}\t{altitude_m}\t1"
    )

    for i, ((lat, lon), heading) in enumerate(zip(waypoints[1:], headings[1:]), start=2):
        lines.append(
            f"{i}\t0\t3\t{MAV_CMD_NAV_WAYPOINT}\t0\t0\t0\t{heading:.1f}\t"
            f"{lat:.7f}\t{lon:.7f}\t{altitude_m}\t1"
        )

    rtl_index = len(waypoints) + 1
    lines.append(f"{rtl_index}\t0\t3\t{MAV_CMD_NAV_RETURN_TO_LAUNCH}\t0\t0\t0\t0\t0\t0\t0\t1")

    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


# ============================================================
# MAIN PROGRAM
# ============================================================

def generate_missions(site_label, boundary_text, bases_text, output_folder,
                       max_flight_time_min=MAX_FLIGHT_TIME_MIN,
                       drone_speed_mps=DRONE_SPEED_MPS, log=print, *,
                       render_map=True, assess_zone=None):
    """
    Runs the whole equal-zone mission-planning pipeline for one site:
    resolve the boundary, download buildings, split them into per-base
    battery missions, export each mission's .waypoints file, and build
    the folium map -- everything main() below used to do inline against
    the module's own SITE_LABEL/BOUNDARY_TEXT/BASES_TEXT constants.
    Pulled out so both main() (the command-line script) and a UI (see
    app.py) can drive the exact same logic with their own
    site/boundary/bases values instead of editing this file's constants.

    max_flight_time_min is the drone's guaranteed minimum flight time on
    one battery, in minutes, and drone_speed_mps its cruise speed --
    together (with FLIGHT_TIME_SAFETY_MARGIN, a fixed default) these set
    each mission's round-trip distance budget, since this script doesn't
    assume any particular drone. A faster drone, or one rated for a
    longer flight, gets a proportionally larger budget, and therefore
    fewer, longer missions, than the defaults.

    log(str) is called with the same progress lines main() used to print
    straight to the terminal -- pass a different callable to capture or
    display them elsewhere instead.

    With assess_zone, plan each cluster separately. The callback takes its
    waypoint file and round-trip distance and returns predicted battery
    use (%) and a reason when it cannot be flown.

    Returns a dict:
      ok: bool -- False means stop and check "error" instead of the rest
      error: str or None
      site_id: str
      site_map: folium.Map or None
      missions: list of dicts, each with base (1-based), local_i
                (1-based, per base), length_m, building_count,
                waypoint_count, path (a Path the .waypoints file was
                written to, or None if the mission had under 2 waypoints
                to export)
      total_distance_m: float
      buildings_found: int
      clusters: int
      max_flight_time_min, drone_speed_mps, max_mission_distance_m: the
        drone parameters actually used for this run (echoed back so a
        caller can report them alongside the results, even if its own
        input widgets get changed again afterwards)
    """
    output_folder.mkdir(exist_ok=True)

    ox.settings.use_cache = True
    ox.settings.log_console = False

    usable_flight_time_min = max_flight_time_min * FLIGHT_TIME_SAFETY_MARGIN
    max_mission_distance_m = drone_speed_mps * usable_flight_time_min * 60

    site_id = re.sub(r"[^a-z0-9]+", "_", site_label.lower()).strip("_")
    failure = {"ok": False, "error": None, "site_id": site_id, "site_map": None,
               "missions": [], "total_distance_m": 0.0, "buildings_found": 0, "clusters": 0,
               "max_flight_time_min": max_flight_time_min, "drone_speed_mps": drone_speed_mps,
               "max_mission_distance_m": max_mission_distance_m}

    log(f"Building equal-zone patrol missions for: {site_label}")

    if boundary_text.strip():
        log("Using the pasted boundary...")
    else:
        log(f'Looking up "{site_label}" on OpenStreetMap for its boundary...')
    try:
        boundary_points, site_polygon = resolve_site_boundary(site_label, boundary_text)
    except Exception as exc:
        return {**failure, "error": f"Could not determine the site boundary: {exc}"}

    center_lat, center_lon = get_polygon_center(boundary_points)

    if not site_polygon.is_valid:
        return {**failure, "error": (
            "The site boundary doesn't form a simple polygon -- if it came from pasted "
            "coordinates, the corners likely aren't in order (go clockwise from the "
            "top-left corner: top-left, top-right, bottom-right, bottom-left)."
        )}

    if bases_text.strip():
        try:
            base_points_latlon = parse_base_points(bases_text)
        except Exception as exc:
            return {**failure, "error": f"Could not read the base coordinates: {exc}"}
    else:
        base_points_latlon = [(center_lat, center_lon)]
        log("No base provided -- using the site's centre as the default base.")

    use_cput_buildings = CPUT_BUILDINGS_FILE.is_file() and CPUT_BUILDINGS_AREA.covers(site_polygon)
    try:
        if use_cput_buildings:
            log("Loading building footprints from the bundled CPUT Bellville data...")
            buildings = ox.features.features_from_xml(
                CPUT_BUILDINGS_FILE, polygon=site_polygon, tags={"building": True},
            )
        else:
            log("Fetching building footprints from OpenStreetMap. A new area may take a few minutes...")
            buildings = ox.features_from_polygon(site_polygon, tags={"building": True})
    except ox._errors.InsufficientResponseError:
        return {**failure, "error": "No buildings found inside the selected boundary."}
    except Exception as exc:
        log(str(exc).splitlines()[0] if str(exc) else type(exc).__name__)
        error = (
            "Could not read the CPUT Bellville building data. Make sure the cache folder is present."
            if use_cput_buildings else
            "Could not load buildings from OpenStreetMap. Retry in a moment or use the CPUT Bellville demo."
        )
        return {**failure, "error": error}

    buildings = buildings[buildings.intersects(site_polygon)]

    if buildings.empty:
        return {**failure, "error": "No buildings found inside the selected boundary."}

    log(f"Buildings found: {len(buildings)}")

    buildings_proj = ox.projection.project_gdf(buildings)
    target_crs = buildings_proj.crs

    building_polys = [geom for geom in buildings_proj.geometry if geom is not None and not geom.is_empty]

    log(f"Merging buildings within {BUILDING_CLEARANCE_M} m of each other...")
    blobs = merge_building_blobs(building_polys, BUILDING_CLEARANCE_M)
    if not blobs:
        return {**failure, "error": "No building polygons in the selected boundary."}
    log(f"Building clusters to patrol: {len(blobs)}")

    enclosed_courtyards = sum(len(blob.interiors) for blob in blobs)
    if enclosed_courtyards:
        log(f"Note: {enclosed_courtyards} enclosed courtyard(s) fully surrounded by "
            "buildings are not patrolled (only outer perimeters are flown).")

    transformer = pyproj.Transformer.from_crs("EPSG:4326", target_crs, always_xy=True)
    center_x, center_y = transformer.transform(center_lon, center_lat)

    base_points_proj = []
    for lat, lon in base_points_latlon:
        x, y = transformer.transform(lon, lat)
        base_points_proj.append(Point(x, y))

    log(f"Assigning buildings to {len(base_points_latlon)} base(s) (nearest-base split)...")
    territories = assign_blobs_to_bases(blobs, base_points_proj)
    for b, indices in enumerate(territories, start=1):
        log(f"  Base {b}: {len(indices)} building cluster(s)")

    log(f"Growing missions per base (max {max_mission_distance_m:.0f} m round trip, "
        f"{usable_flight_time_min:.1f} min usable flight time each)...")

    # (base_index, coords_proj, building_count) per mission, in the order
    # each base's missions were grown -- base 1's missions all come
    # before base 2's, and so on.
    all_missions = []
    mission_zones = []
    for b, indices in enumerate(territories):
        if not indices:
            continue
        base_blobs = [blobs[i] for i in indices]
        if assess_zone is not None:
            tree = STRtree([blob.exterior for blob in base_blobs])
            for local_index, global_index in enumerate(indices):
                coords, count = build_mission_coords({local_index}, base_blobs, tree, base_points_proj[b])
                all_missions.append((b, coords, count))
                mission_zones.append(global_index)
            continue
        base_missions = build_zone_missions(
            base_blobs, base_points_proj[b], max_mission_distance_m,
            NEIGHBORHOOD_GAP_M, NEIGHBORHOOD_MAX_EXTENT_M
        )
        for coords, count in base_missions:
            all_missions.append((b, coords, count))

    missions_proj = [coords for _, coords, _ in all_missions]
    mission_base_index = [b for b, _, _ in all_missions]
    mission_building_counts = [count for _, _, count in all_missions]
    mission_lengths_m = [
        LineString(mission).length if len(mission) > 1 else 0.0
        for mission in missions_proj
    ]
    total_mission_distance_m = sum(mission_lengths_m)

    mission_local_number = []
    seen_per_base = [0] * len(base_points_latlon)
    for b in mission_base_index:
        seen_per_base[b] += 1
        mission_local_number.append(seen_per_base[b])

    log(f"Missions needed: {len(missions_proj)} "
        f"({min(mission_lengths_m) / 1000:.2f}-{max(mission_lengths_m) / 1000:.2f} km each, "
        f"budget {max_mission_distance_m / 1000:.2f} km)")
    for b, local_i, length_m, building_count in zip(
        mission_base_index, mission_local_number, mission_lengths_m, mission_building_counts
    ):
        if length_m > max_mission_distance_m:
            log(f"  Warning: Base {b + 1}, mission {local_i} is over budget: "
                f"{length_m:.0f} m, {building_count} building cluster(s) "
                "-- too big/too far to split further")
    for b in range(len(base_points_latlon)):
        base_total = sum(l for bi, l in zip(mission_base_index, mission_lengths_m) if bi == b)
        log(f"  Base {b + 1}: {seen_per_base[b]} mission(s), {base_total / 1000:.2f} km")
    log(f"Total distance across all missions: {total_mission_distance_m / 1000:.2f} km")

    back_transformer = pyproj.Transformer.from_crs(target_crs, "EPSG:4326", always_xy=True)
    missions_latlon = [
        [(lat, lon) for lon, lat in (back_transformer.transform(x, y) for x, y in mission)]
        for mission in missions_proj
    ]

    missions_waypoints_proj = [
        reduce_to_waypoints(mission, WAYPOINT_SIMPLIFY_TOLERANCE_M, MIN_TURN_ANGLE_DEG)
        for mission in missions_proj
    ]
    missions_waypoints_latlon = [
        [(lat, lon) for lon, lat in (back_transformer.transform(x, y) for x, y in waypoints)]
        for waypoints in missions_waypoints_proj
    ]
    waypoint_counts = [len(w) for w in missions_waypoints_proj]
    log(f"Waypoints per mission: {min(waypoint_counts)}-{max(waypoint_counts)} "
        f"(tolerance {WAYPOINT_SIMPLIFY_TOLERANCE_M} m, min turn angle {MIN_TURN_ANGLE_DEG} deg), "
        f"{sum(waypoint_counts)} total")

    missions_headings = [compute_headings(waypoints) for waypoints in missions_waypoints_latlon]

    mission_records, zone_status, eligible_indices = [], [], []
    for i, (b, local_i, waypoints, headings, length_m, building_count) in enumerate(zip(
        mission_base_index, mission_local_number, missions_waypoints_latlon,
        missions_headings, mission_lengths_m, mission_building_counts
    )):
        mission_path = None
        if len(waypoints) >= 2:
            mission_path = output_folder / f"{site_id}_base{b + 1}_mission_{local_i}.waypoints"
            export_qgc_waypoints(mission_path, waypoints, headings, DRONE_ALTITUDE_M)

        if assess_zone is not None:
            battery_pct, reason = assess_zone(mission_path, length_m)
            zone_status.append(dict(index=mission_zones[i], battery_pct=battery_pct,
                                    reason=reason, length_m=length_m, base=b + 1))
            if reason:
                if mission_path is not None:
                    mission_path.unlink()
                continue

        eligible_indices.append(i)
        mission_records.append({
            "base": b + 1,
            "local_i": local_i,
            "length_m": length_m,
            "building_count": building_count,
            "waypoint_count": len(waypoints),
            "path": mission_path,
        })
    total_mission_distance_m = sum(m["length_m"] for m in mission_records)
    log(f"Mission files exported to: {output_folder}\\ ({len(mission_records)} files)")

    result = {
        "ok": True,
        "error": None,
        "site_id": site_id,
        "site_map": None,
        "missions": mission_records,
        "zone_status": zone_status,
        "total_distance_m": total_mission_distance_m,
        "buildings_found": len(buildings),
        "clusters": len(blobs),
        "max_flight_time_min": max_flight_time_min,
        "drone_speed_mps": drone_speed_mps,
        "max_mission_distance_m": max_mission_distance_m,
    }
    if not render_map:
        return result

    # ========================================================
    # MAP CREATION
    # ========================================================

    site_map = folium.Map(
        location=[center_lat, center_lon],
        zoom_start=17,
        tiles=None
    )
    # control=False keeps this out of the layer control entirely, so
    # switching between missions below never hides the map background --
    # only the missions themselves (also registered as "base layers", so
    # they behave as radio buttons: picking one hides the others) compete.
    # Satellite background (Esri World Imagery): works even when the map is
    # opened as a local file, unlike the OpenStreetMap tile servers, which
    # block requests that carry no web address (Referer)
    folium.TileLayer(
        tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
        attr="Tiles &copy; Esri",
        name="Satellite (Esri)",
        max_zoom=19,
        control=False,
    ).add_to(site_map)

    site_map.fit_bounds(boundary_points)

    folium.Polygon(
        locations=boundary_points,
        color="red",
        weight=4,
        fill=True,
        fill_opacity=0.05,
        tooltip=f"{site_label} boundary"
    ).add_to(site_map)

    for _, row in buildings.iterrows():
        if row.geometry is None or row.geometry.geom_type not in {"Polygon", "MultiPolygon"}:
            continue

        geom = row.geometry
        polygons = geom.geoms if geom.geom_type == "MultiPolygon" else [geom]

        for polygon in polygons:
            coords = [(lat, lon) for lon, lat in polygon.exterior.coords]
            folium.Polygon(
                locations=coords,
                color="saddlebrown",
                weight=1,
                fill=True,
                fill_color="saddlebrown",
                fill_opacity=0.4,
                tooltip="Building"
            ).add_to(site_map)

    if zone_status:
        zone_layer = folium.FeatureGroup(name="Green: reachable | Red: blocked")
        for zone in zone_status:
            polygon = blobs[zone["index"]]
            points = [(lat, lon) for lon, lat in (
                back_transformer.transform(x, y) for x, y in polygon.exterior.coords
            )]
            reason = zone["reason"]
            color = "#d62728" if reason else "#16864d"
            battery_pct = zone["battery_pct"]
            charge = f" · {battery_pct:.1f}% predicted battery use" if battery_pct is not None else ""
            folium.Polygon(
                points, color=color, fill_color=color, fill=True, weight=3, fill_opacity=0.52,
                tooltip=(f"Zone {zone['index'] + 1} · Base {zone['base']} · "
                         f"{reason or 'Reachable'} · {zone['length_m'] / 1000:.2f} km round trip{charge}"),
            ).add_to(zone_layer)
        zone_layer.add_to(site_map)

    base_color_families = [
        ["blue", "cadetblue", "darkblue", "lightblue"],
        ["green", "darkgreen", "lightgreen", "cadetblue"],
        ["orange", "darkred", "red", "beige"],
        ["purple", "pink", "black", "gray"],
    ]

    for i in eligible_indices:
        mission_coords = missions_latlon[i]
        b, local_i = mission_base_index[i], mission_local_number[i]
        if len(mission_coords) < 2:
            continue

        colors = base_color_families[b % len(base_color_families)]
        color = colors[(local_i - 1) % len(colors)]

        mission_layer = folium.FeatureGroup(
            name=(
                f"Base {b + 1}, mission {local_i} ({mission_lengths_m[i] / 1000:.2f} km, "
                f"{mission_building_counts[i]} building(s))"
            ),
            overlay=bool(zone_status),
            show=(i == eligible_indices[0])
        )

        folium.PolyLine(
            mission_coords,
            color=color,
            weight=4,
            opacity=0.9,
            tooltip=f"Base {b + 1}, mission {local_i}: {mission_lengths_m[i] / 1000:.2f} km, "
                     f"{mission_building_counts[i]} building(s)"
        ).add_to(mission_layer)

        for wp_index, (lat, lon) in enumerate(missions_waypoints_latlon[i], start=1):
            folium.CircleMarker(
                location=[lat, lon],
                radius=4,
                color=color,
                fill=True,
                fill_color="white",
                fill_opacity=1.0,
                weight=2,
                tooltip=f"Base {b + 1}, mission {local_i}, waypoint {wp_index}"
            ).add_to(mission_layer)

        mission_layer.add_to(site_map)

    for b, (lat, lon) in enumerate(base_points_latlon, start=1):
        base_mission_count = sum(m["base"] == b for m in mission_records)
        folium.Marker(
            location=[lat, lon],
            popup=f"<b>Base {b}</b><br>{base_mission_count} mission(s)",
            tooltip=f"Base {b}",
            icon=folium.Icon(color="black", icon="home")
        ).add_to(site_map)

    folium.Marker(
        location=[center_lat, center_lon],
        popup=(
            f"<b>{site_label}</b><br>"
            f"Total distance: {total_mission_distance_m:.0f} m ({total_mission_distance_m / 1000:.2f} km)<br>"
            f"Missions planned: {len(mission_records)} across {len(base_points_latlon)} base(s) "
            f"(max {max_mission_distance_m:.0f} m each)<br>"
            f"Buildings mapped: {len(building_polys)} ({len(blobs)} cluster(s))"
        ),
        tooltip="Mission summary",
        icon=folium.Icon(color="blue", icon="info-sign")
    ).add_to(site_map)

    folium.LatLngPopup().add_to(site_map)

    folium.LayerControl(collapsed=False).add_to(site_map)

    return {**result, "site_map": site_map}


def main():
    result = generate_missions(SITE_LABEL, BOUNDARY_TEXT, BASES_TEXT, OUTPUT_FOLDER)

    if not result["ok"]:
        print(result["error"])
        return

    result["site_map"].save(OUTPUT_MAP)

    print("\nDone.")
    print(f"Map saved: {OUTPUT_MAP}")

    webbrowser.open(OUTPUT_MAP.resolve().as_uri())


if __name__ == "__main__":
    main()
