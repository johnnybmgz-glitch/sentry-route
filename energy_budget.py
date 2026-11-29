"""
Energy-aware mission budget for route_planner.py
================================================

The planner normally gives every mission the same round-trip distance
budget: cruise speed x flight time x 0.8. That assumes the drone always
flies at cruise speed. Around buildings it does not -- it brakes and
re-accelerates at every corner, and a multirotor uses energy per second,
not per metre -- so the fixed budget under-estimates every mission.

This module adds a neural network (multilayer perceptron, 64 and 32
neurons) trained on ArduPilot SITL flights of the planner's own missions.
For each leg of a mission (one waypoint to the next) it predicts the
battery charge from: cruise speed, forecast wind speed, head-wind and
cross-wind along the leg, leg length, turn angle, and whether it is the
return-and-land leg. A mission's energy = take-off charge + sum of legs.

learned_plan() looks for a distance budget that covers the site within
the usable battery charge. If full coverage cannot fit, the planner
tests each cluster individually and shows which routes can return.

Only numpy is needed: the network weights are stored in
leg_energy_model.json and the forward pass is done here by hand.
Values are in mAh of the simulated ArduPilot quadcopter; refit the network
on real flight logs before trusting the absolute numbers for another drone.
"""

import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

MODEL_FILE = Path(__file__).resolve().parent / "leg_energy_model.json"
MARGIN = 0.8


def load_model(path=MODEL_FILE):
    m = json.loads(Path(path).read_text())
    m["W"] = [np.array(w) for w in m["W"]]
    m["b"] = [np.array(b) for b in m["b"]]
    m["mean"], m["scale"] = np.array(m["mean"]), np.array(m["scale"])
    return m


def _forward(m, X):
    h = (X - m["mean"]) / m["scale"]
    for i, (w, b) in enumerate(zip(m["W"], m["b"])):
        h = h @ w + b
        if i < len(m["W"]) - 1:
            h = np.maximum(h, 0.0)       # ReLU on hidden layers
    return np.clip(h.ravel(), 0.0, None)


def battery_capacity_mah(m, flight_time_min):
    """Capacity of a drone rated for flight_time_min at the calm-air cruise current."""
    return m["i_calm_A"] * flight_time_min * 60 / 3.6


def mission_legs(waypoints_path, wind_mps, wind_from_deg, cruise_mps):
    """Leg features of one exported .waypoints file (QGC WPL 110)."""
    items = []
    for line in Path(waypoints_path).read_text().splitlines()[1:]:
        f = line.split("\t")
        if len(f) >= 12:
            items.append((float(f[8]), float(f[9])))
    lat0, lon0 = items[0]
    pts = [((lo - lon0) * 111_320 * math.cos(math.radians(lat0)), (la - lat0) * 111_320) for la, lo in items]
    rtl = len(items) - 1
    rows, prev_b = [], None
    for k in range(2, rtl + 1):
        a = pts[k - 1] if k > 2 else pts[0]
        b = pts[0] if k == rtl else pts[k]
        d = math.hypot(b[0] - a[0], b[1] - a[1])
        br = math.degrees(math.atan2(b[0] - a[0], b[1] - a[1])) % 360 if d > 0.5 else (prev_b or 0.0)
        turn = 0.0 if prev_b is None else abs((br - prev_b + 180) % 360 - 180)
        rel = math.radians(br - wind_from_deg)
        rows.append([cruise_mps, wind_mps, wind_mps * math.cos(rel), abs(wind_mps * math.sin(rel)), d, turn,
                     float(k == rtl)])
        prev_b = br
    return np.array(rows)


def mission_energy_mah(m, waypoints_path, wind_mps, wind_from_deg, cruise_mps):
    legs = mission_legs(waypoints_path, wind_mps, wind_from_deg, cruise_mps)
    return m["takeoff_mah"] + float(_forward(m, legs).sum())


def out_of_range_warnings(m, wind_mps, cruise_mps):
    r = m["trained_ranges"]
    w = []
    if not r["cruise_mps"][0] - 0.5 <= cruise_mps <= r["cruise_mps"][1] + 0.5:
        w.append(f"Cruise speed {cruise_mps:g} m/s is outside the training range "
                 f"({r['cruise_mps'][0]:g} to {r['cruise_mps'][1]:g} m/s): predictions are extrapolated.")
    if wind_mps > r["wind_mps"][1]:
        w.append(f"Wind {wind_mps:g} m/s exceeds the training maximum of "
                 f"{r['wind_mps'][1]:g} m/s. Predictions are extrapolated.")
    return w


def learned_plan(generate_missions, site_label, boundary_text, bases_text, output_folder,
                 flight_time_min, cruise_mps, wind_mps, wind_from_deg, log=print,
                 tolerance_min=0.25):
    """
    Runs the planner with the largest budget whose missions all fit the usable
    charge for this wind (bisection on the planner's flight-time input).
    Returns (result, info): result is the planner's own result dict for the
    chosen budget; info holds capacity, usable charge and per-mission energy.
    """
    m = load_model()
    warnings = out_of_range_warnings(m, wind_mps, cruise_mps)
    capacity = battery_capacity_mah(m, flight_time_min)
    usable = MARGIN * capacity
    max_round_trip_m = MARGIN * flight_time_min * cruise_mps * 60
    output_folder = Path(output_folder)
    output_folder.mkdir(parents=True, exist_ok=True)

    def estimate(path):
        return mission_energy_mah(m, path, wind_mps, wind_from_deg, cruise_mps)

    def run(t_min, trial_folder, render_map=False):
        res = generate_missions(site_label, boundary_text, bases_text, trial_folder,
                                max_flight_time_min=t_min, drone_speed_mps=cruise_mps,
                                render_map=render_map, log=lambda s: None)
        if not res["ok"]:
            return res, None
        paths = [x["path"] for x in res["missions"]]
        energies = ([estimate(path) for path in paths]
                    if paths and all(path is not None for path in paths) else None)
        return res, energies

    def fits(result, energies):
        return (bool(energies)
                and all(math.isfinite(e) and e <= usable for e in energies)
                and all(mission['length_m'] <= max_round_trip_m for mission in result['missions']))

    def assess_zone(path, length_m):
        if path is None:
            return None, "No round-trip route"
        charge = estimate(path)
        if not math.isfinite(charge):
            return None, "No battery estimate"
        pct = charge / capacity * 100
        if charge > usable:
            return pct, "Return trip exceeds usable battery"
        if length_m > max_round_trip_m:
            return pct, "Return trip exceeds flight-time limit"
        return pct, None

    with TemporaryDirectory(prefix=".energy_", dir=output_folder) as work:
        work = Path(work)
        lo, hi, best = 1.0, flight_time_min, None
        result, energies = run(hi, work / "full_budget")
        if not result["ok"]:
            return result, None
        if fits(result, energies):
            best = hi
        else:
            while hi - lo > tolerance_min:
                mid = (lo + hi) / 2
                result, energies = run(mid, work / "trial")
                if not result["ok"]:
                    return result, None
                ok = fits(result, energies)
                log(f"  budget {mid * MARGIN * cruise_mps * 60:.0f} m -> highest mission "
                    f"{max(energies) / capacity * 100 if energies else 0:.1f} % of battery "
                    f"({'fits' if ok else 'too big'})")
                if ok:
                    lo, best = mid, mid
                else:
                    hi = mid
            if best is None:
                result, energies = run(lo, work / "minimum")
                if not result["ok"]:
                    return result, None
                if fits(result, energies):
                    best = lo
        if best is not None:
            result, energies = run(best, work / "chosen", render_map=True)
            if not result["ok"]:
                return result, None

        if best is None or not fits(result, energies):
            best = None
            log("Checking the round trip for each zone...")
            result = generate_missions(
                site_label, boundary_text, bases_text, work / "zones",
                max_flight_time_min=flight_time_min, drone_speed_mps=cruise_mps,
                assess_zone=assess_zone, log=log,
            )
            if not result["ok"]:
                return result, None
            energies = [zone["battery_pct"] / 100 * capacity
                        for zone in result["zone_status"] if not zone["reason"]]

        # Only the selected plan is published. Trial files stay private to this run.
        for mission in result["missions"]:
            destination = output_folder / mission["path"].name
            mission["path"].replace(destination)
            mission["path"] = destination
    if best is not None:
        log(f"Learned budget: {best * MARGIN * cruise_mps * 60:.0f} m per mission "
            f"(fixed rule would give {flight_time_min * MARGIN * cruise_mps * 60:.0f} m)")
    info = dict(capacity_mah=capacity, usable_mah=usable, budget_min=best, wind_mps=wind_mps,
                wind_from_deg=wind_from_deg, energies_mah=energies,
                warnings=warnings)
    return result, info


def fixed_plan_check(result, flight_time_min, cruise_mps, wind_mps, wind_from_deg):
    """Predicted energy of the missions of a normal (fixed-budget) run, for display."""
    m = load_model()
    capacity = battery_capacity_mah(m, flight_time_min)
    e = [mission_energy_mah(m, x["path"], wind_mps, wind_from_deg, cruise_mps)
         for x in result["missions"] if x["path"] is not None]
    return dict(capacity_mah=capacity, usable_mah=MARGIN * capacity, energies_mah=e,
                warnings=out_of_range_warnings(m, wind_mps, cruise_mps))
