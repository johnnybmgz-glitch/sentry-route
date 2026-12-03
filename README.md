MISSING# SentryRoute

**Battery-aware patrol mission planner for surveillance drones.**

![How SentryRoute plans a drone patrol](docs/how_it_works.png)

SentryRoute turns a site into ready-to-fly drone patrol missions. You find the site on a map, click its boundary and the take-off point, enter the drone's flight time and speed, and the app plans routes that circle every building on the site. The patrol is split into as many missions as the battery requires, and each mission is exported as a `.waypoints` file that ArduPilot ground stations (Mission Planner, QGroundControl) can load directly.

It runs in the browser on your own computer. No drone, account or paid service is needed to plan missions.

## Why this project

Most open drone planning tools are built for mapping: they sweep a field in parallel lines to take photos. A security patrol is a different problem. The drone has to follow the outline of buildings, keep a safe distance from walls, come back to its base before the battery runs out, and cover the whole site across several flights. SentryRoute is built for that case.

## Animated walkthrough

![Animated walkthrough of the SentryRoute planner on the CPUT Bellville campus](docs/how_it_works_animated.gif)

The animation runs the real planner on the bundled CPUT Bellville data, so every building, route and number on screen comes from an actual run: 95 footprints merged into 33 clusters and 27 groups, a 2 880 m budget, 12 missions, then the battery and wind network and its budget search in a 10 m/s wind. A full HD version is in [`docs/how_it_works_animated.mp4`](docs/how_it_works_animated.mp4).

It is drawn by [`docs/make_animated_flowchart.py`](docs/make_animated_flowchart.py) with [Manim](https://www.manim.community/). To render it yourself from the repository root:

```bash
pip install -r requirements.txt manim
manim -qh docs/make_animated_flowchart.py SentryRouteFlow
```

## Features

* **Find any site by name** and click its boundary and drone base(s) directly on the map
* **Building footprints from OpenStreetMap**, merged so the route keeps a 4 m clearance from walls
* **Patrol loops around every building group**, linked into missions that each fit one battery
* **Compact missions**: after a first pass, groups of buildings are moved to the nearest mission that still has room, so each flight stays in one area of the site
* **Several drone bases** supported: each building is served by its nearest base
* **Battery and wind mode**: a neural network predicts each mission's battery use for a forecast wind and resizes the missions so every one of them can return safely
* **Export** of every mission as a QGC WPL 110 `.waypoints` file (take-off, patrol, return to launch) plus an interactive HTML map and a text summary

## How it works

![The three planning stages on the CPUT Bellville campus](docs/planning_steps.png)

1. **Site**: the boundary polygon comes from the clicked points (or from OpenStreetMap when the site is mapped there).
2. **Buildings**: footprints inside the boundary are downloaded from OpenStreetMap, projected to metres and merged when they are closer than the clearance distance.
3. **Neighbourhoods**: nearby buildings are grouped so the drone patrols a group in one go instead of crossing the site repeatedly.
4. **Mission budget**: each mission gets a round-trip distance budget of cruise speed × flight time × 0.8 (20 % safety reserve).
5. **Mission building**: groups are added to missions until the budget is reached, then a local search moves whole groups to nearer missions that still have room.
6. **Waypoints**: each route is simplified (Douglas-Peucker, 3 m tolerance), keeping only real turns, and written with headings at 25 m altitude.

### Battery and wind (neural network)

A fixed distance budget assumes the drone always flies at cruise speed. Around buildings it does not: it brakes and accelerates at every corner, and wind changes the cost of every leg. In this mode, a multilayer perceptron (64 and 32 neurons) trained on ArduPilot SITL flights of the planner's own missions predicts the battery charge of each leg from the cruise speed, wind speed, head-wind and cross-wind components, leg length, turn angle and whether it is the return leg. The planner then searches for the largest mission budget whose missions all fit within 80 % of the battery capacity.

The network only needs NumPy at run time: the weights are stored in `leg_energy_model.json`.

![Fixed rule against the battery and wind network on CPUT Bellville](docs/battery_wind_split.png)

With the fixed rule at 5 m/s, each mission may be 4.8 km long. With a 10 m/s south-east wind, the network finds that this is too much for the battery and limits each mission to about 3.2 km, so the patrol is flown in 9 missions instead of 7.

## Results on a real site

Reference runs on the CPUT Bellville campus with one base and a 20 min rated flight time. OpenStreetMap draws the campus as 95 separate building footprints (teaching blocks, covered walkways, residences, guardhouses, greenhouses and so on). Footprints closer than 4 m are merged, which leaves 33 groups for the drone to patrol.

![95 OpenStreetMap footprints merged into 33 patrol groups](docs/buildings_to_groups.png)


| Settings | Missions | Total patrol distance |
|---|---|---|
| 3 m/s cruise, fixed budget | 12 | 24.343 km |
| 5 m/s cruise, fixed budget | 7 | 25.787 km |
| 5 m/s cruise, battery and wind mode, 10 m/s wind from the south-east | 9 | 24.514 km |

In strong wind, the neural network mode splits the patrol into more, shorter missions so each flight keeps its battery reserve. The 12 missions of the first run are in [`examples/cput_bellville_20min_3mps`](examples/cput_bellville_20min_3mps).

## Quick start

Requires Python 3.10 or newer.

```bash
git clone https://github.com/johnnybmgz-glitch/sentry-route.git
cd sentry-route
pip install -r requirements.txt
python -m streamlit run app.py
```

On Windows you can also double-click `run_app.bat`. The app opens in your browser.

To try it immediately, click **Load CPUT demo** (or **Run CPUT wind demo**) in the left panel, then **Launch**. The CPUT building data is included in `cache/`, so the demo works offline.

### Planning your own site

![The SentryRoute interface with its main controls numbered](docs/app_annotated.jpg)

1. In the **Find Coordinates** tab, type the site name and click **Search**.
2. Choose **Site boundary**, click the corners of the site on the map, then **Validate**.
3. Choose **Drone base(s)**, click the take-off point, then **Validate**.
4. Set the site name, the drone's flight time and its cruise speed on the left.
5. Optionally turn on **Battery and wind** and enter the forecast wind.
6. Click **Launch**. The **Generated Missions** tab shows the map, the summary and a download button for each mission.

## Project structure

| File | Role |
|---|---|
| `app.py` | Web interface (Streamlit): map, site configuration, results and downloads |
| `route_planner.py` | Planning engine: buildings, patrol loops, mission splitting, waypoint export |
| `energy_budget.py` | Battery and wind neural network and the budget search |
| `leg_energy_model.json` | Trained network weights |
| `docs/make_animated_flowchart.py` | Animated flowchart of the planner (Manim) |
| `cache/` | OpenStreetMap building data for the CPUT demo |
| `examples/` | Reference missions |
| `run_app.bat` | One-click launcher for Windows |

## Limitations

* The energy model was trained on a simulated ArduPilot quadcopter (SITL). Its absolute values should be refitted on real flight logs before relying on them for another drone.
* Route quality depends on how well the site's buildings are drawn in OpenStreetMap.
* Missions are planned at a fixed altitude of 25 m and do not account for terrain or tall obstacles. Always check missions in a simulator and follow local drone regulations before flying.

## Background

SentryRoute was developed as part of my BEng Tech Honours research project in Electrical Engineering at the Cape Peninsula University of Technology (CPUT), on a semi-autonomous patrol drone system for surveillance. The missions it produces were tested in the ArduPilot SITL simulator.

## Data and credits

* Building footprints © OpenStreetMap contributors, available under the Open Database License (ODbL).
* Satellite map background from Esri World Imagery.
* Built with Streamlit, OSMnx, Shapely, Folium and NumPy.

## Author

**Johnny Lukanka**, Electrical Engineering, Cape Peninsula University of Technology

## License

MIT License. See [LICENSE](LICENSE).
