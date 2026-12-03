"""
Animated flowchart of how SentryRoute plans a drone patrol.

The animation runs the real planner on the bundled CPUT Bellville data, so
every building, route and number shown on screen comes from an actual run.

Render from the repository root:
    pip install -r requirements.txt manim
    manim -qh docs/make_animated_flowchart.py SentryRouteFlow

Manim writes the video to media/videos/make_animated_flowchart/1080p60/.
"""

import re
import sys
import tempfile
from pathlib import Path

import numpy as np
import osmnx as ox
import pyproj
from manim import *

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
import energy_budget as eb  # noqa: E402
import route_planner as rp  # noqa: E402


# Colours and fonts
BG = "#F8F7F4"
INK = "#23272E"
GREY = "#6B7280"
LIGHT = "#D9DCE1"
ACCENT = "#C56E33"
ACCENT_SOFT = "#FBF0E7"
DONE = "#5E8C6E"
DONE_SOFT = "#EDF3EF"
NN = "#7E6A98"
NN_SOFT = "#F1ECF6"
FOOTPRINT = "#AEB5BF"
CODE_BG = "#2B2F36"
MISSION_COLOURS = [
    "#4C6A92", "#C56E33", "#5E8C6E", "#A8576B", "#7E6A98", "#B8933F",
    "#4F8794", "#8F6447", "#6577A0", "#738F4F", "#B0695A", "#57707C",
]
FONT = "Inter"
MONO = "DejaVu Sans Mono"

# Demo settings (same as the README results)
FLIGHT_TIME_MIN = 20
CRUISE_MPS = 3.0
WIND_CRUISE_MPS = 5.0
WIND_MPS = 10.0
WIND_FROM_DEG = 135.0

# Layout
COLUMN_X = -4.55
BOX_W, BOX_H, BOX_GAP = 4.6, 0.66, 0.28
FIRST_BOX_Y = 2.32
PANEL_LEFT, PANEL_RIGHT, PANEL_TOP, PANEL_BOTTOM = -1.75, 6.85, 2.65, -3.8
MAP_BOX = (-1.45, 6.55, 1.95, -2.7)   # left, right, top, bottom


def run_planner():
    """Run the planner on the CPUT demo and keep its intermediate results."""
    data = {}
    original = {name: getattr(rp, name) for name in (
        "merge_building_blobs", "build_neighborhoods", "assign_blobs_to_bases", "reduce_to_waypoints")}
    reductions = []

    def merge_spy(polys, clearance):
        clusters = original["merge_building_blobs"](polys, clearance)
        data["footprints"], data["clusters"] = list(polys), clusters
        return clusters

    def groups_spy(blobs, gap, extent):
        groups = original["build_neighborhoods"](blobs, gap, extent)
        data.setdefault("groups", groups)
        return groups

    def bases_spy(blobs, bases):
        territories = original["assign_blobs_to_bases"](blobs, bases)
        data["base"] = (bases[0].x, bases[0].y)
        data.setdefault("territory", territories[0])
        return territories

    def reduce_spy(points, tolerance, min_turn):
        kept = original["reduce_to_waypoints"](points, tolerance, min_turn)
        reductions.append((list(points), kept))
        return kept

    rp.merge_building_blobs = merge_spy
    rp.build_neighborhoods = groups_spy
    rp.assign_blobs_to_bases = bases_spy
    rp.reduce_to_waypoints = reduce_spy

    try:
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)

            # Normal run, 3 m/s
            fixed = rp.generate_missions(rp.SITE_LABEL, rp.BOUNDARY_TEXT, rp.BASES_TEXT, tmp / "fixed",
                                         FLIGHT_TIME_MIN, CRUISE_MPS, log=lambda s: None, render_map=False)
            data["fixed"] = fixed
            data["fixed_routes"] = list(reductions)
            data["waypoint_file"] = fixed["missions"][0]["path"].read_text().splitlines()

            # Fixed rule at 5 m/s, checked against the wind network
            reductions.clear()
            windy_fixed = rp.generate_missions(rp.SITE_LABEL, rp.BOUNDARY_TEXT, rp.BASES_TEXT, tmp / "windy_fixed",
                                               FLIGHT_TIME_MIN, WIND_CRUISE_MPS, log=lambda s: None,
                                               render_map=False)
            check = eb.fixed_plan_check(windy_fixed, FLIGHT_TIME_MIN, WIND_CRUISE_MPS, WIND_MPS, WIND_FROM_DEG)
            data["windy_fixed"] = windy_fixed
            data["windy_fixed_peak"] = max(check["energies_mah"]) / check["capacity_mah"] * 100

            # Battery and wind mode
            def planner_keeping_routes(*args, **kwargs):
                reductions.clear()
                return rp.generate_missions(*args, **kwargs)

            log_lines = []
            wind, info = eb.learned_plan(planner_keeping_routes, rp.SITE_LABEL, rp.BOUNDARY_TEXT, rp.BASES_TEXT,
                                         tmp / "wind", FLIGHT_TIME_MIN, WIND_CRUISE_MPS, WIND_MPS, WIND_FROM_DEG,
                                         log=log_lines.append)
            data["wind"], data["wind_info"] = wind, info
            data["wind_routes"] = [kept for _, kept in reductions]

            # One real leg pushed through the network
            model = eb.load_model()
            legs = eb.mission_legs(wind["missions"][0]["path"], WIND_MPS, WIND_FROM_DEG, WIND_CRUISE_MPS)
            leg = legs[int(np.argmax(legs[:, 4]))]
            data["leg"] = leg
            data["leg_mah"] = float(eb._forward(model, leg[None, :])[0])
            data["takeoff_mah"] = model["takeoff_mah"]
    finally:
        for name, function in original.items():
            setattr(rp, name, function)

    # Budget search steps, as logged by learned_plan
    steps = [(windy_fixed["max_mission_distance_m"], data["windy_fixed_peak"], False)]
    for line in log_lines:
        found = re.search(r"budget (\d+) m -> highest mission ([\d.]+) % of battery \((fits|too big)\)", line)
        if found:
            steps.append((float(found[1]), float(found[2]), found[3] == "fits"))
    data["search"] = steps

    # Site boundary in the same metric projection as the buildings
    boundary_latlon = rp.parse_boundary_points(rp.BOUNDARY_TEXT)
    _, crs = ox.projection.project_geometry(rp.create_osm_polygon(boundary_latlon))
    to_metres = pyproj.Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    data["boundary"] = [to_metres.transform(lon, lat) for lat, lon in boundary_latlon]
    return data


def map_projection(boundary):
    """Return a function that turns planner metres into scene coordinates."""
    xs, ys = zip(*boundary)
    left, right, top, bottom = MAP_BOX
    scale = 0.94 * min((right - left) / (max(xs) - min(xs)), (top - bottom) / (max(ys) - min(ys)))
    cx, cy = (max(xs) + min(xs)) / 2, (max(ys) + min(ys)) / 2
    mx, my = (left + right) / 2, (top + bottom) / 2

    def to_scene(x, y):
        return np.array([mx + (x - cx) * scale, my + (y - cy) * scale, 0.0])

    return to_scene


def fmt(value, decimals=0):
    """Number with a thin space as thousands separator."""
    return f"{value:,.{decimals}f}".replace(",", " ")


def text(content, size=18, colour=INK, weight=NORMAL, font=FONT):
    return Text(content, font=font, font_size=size, color=colour, weight=weight)


class SentryRouteFlow(Scene):

    def construct(self):
        self.camera.background_color = BG
        self.data = run_planner()
        self.to_scene = map_projection(self.data["boundary"])

        self.build_layout()
        self.step_site()
        self.step_buildings()
        self.step_clearance()
        self.step_groups()
        self.step_budget()
        self.step_missions()
        self.step_waypoints()
        self.show_summary()
        self.wind_network()
        self.wind_search()
        self.wind_result()
        self.outro()

    # Flowchart boxes and the side panel

    def build_layout(self):
        title = text("How SentryRoute plans a drone patrol", 34, weight=BOLD).move_to([0, 3.55, 0])
        subtitle = text("Real run on the CPUT Bellville campus, 20 min battery, 3 m/s cruise speed", 18, GREY)
        subtitle.next_to(title, DOWN, buff=0.14)

        steps = [
            ("Site and base", "Boundary and base clicked on the map"),
            ("Building footprints", "Read from OpenStreetMap, in metres"),
            ("4 m clearance", "Buffered footprints fused into clusters"),
            ("Neighbourhood groups", "Clusters within 30 m flown together"),
            ("Battery budget", "Speed × flight time × 0.8 per mission"),
            ("Mission building", "Greedy fill, then local search"),
            ("Waypoints and export", "Douglas-Peucker, QGC WPL 110 files"),
        ]
        self.boxes, self.links = [], []
        for i, (name, detail) in enumerate(steps):
            y = FIRST_BOX_Y - i * (BOX_H + BOX_GAP)
            self.boxes.append(self.make_box(i + 1, name, detail, y))
        for upper, lower in zip(self.boxes, self.boxes[1:]):
            self.links.append(self.make_link(upper[0].get_bottom(), lower[0].get_top()))

        panel = RoundedRectangle(corner_radius=0.22, width=PANEL_RIGHT - PANEL_LEFT, height=PANEL_TOP - PANEL_BOTTOM,
                                 fill_color=WHITE, fill_opacity=1, stroke_color=LIGHT, stroke_width=1.5)
        panel.move_to([(PANEL_LEFT + PANEL_RIGHT) / 2, (PANEL_TOP + PANEL_BOTTOM) / 2, 0])
        divider = Line([PANEL_LEFT + 0.25, -2.92, 0], [PANEL_RIGHT - 0.25, -2.92, 0], stroke_color=LIGHT,
                       stroke_width=1)

        self.tag = VMobject()
        self.counter = VMobject()
        self.caption = VMobject()

        self.play(FadeIn(title, shift=DOWN * 0.2), FadeIn(subtitle), run_time=1)
        self.play(LaggedStart(*[FadeIn(b, shift=RIGHT * 0.2) for b in self.boxes], lag_ratio=0.12),
                  LaggedStart(*[FadeIn(l) for l in self.links], lag_ratio=0.12),
                  FadeIn(panel), Create(divider), run_time=2)

    def make_box(self, number, name, detail, y):
        frame = RoundedRectangle(corner_radius=0.16, width=BOX_W, height=BOX_H, fill_color=WHITE,
                                 fill_opacity=1, stroke_color=LIGHT, stroke_width=1.5).move_to([COLUMN_X, y, 0])
        badge = Circle(radius=0.2, fill_color=LIGHT, fill_opacity=1, stroke_width=0)
        badge.move_to([COLUMN_X - BOX_W / 2 + 0.36, y, 0])
        digit = text(str(number), 17, WHITE, BOLD).move_to(badge)
        name_text = text(name, 19, INK, BOLD)
        name_text.move_to([0, y + 0.13, 0]).align_to(frame, LEFT).shift(RIGHT * 0.74)
        detail_text = text(detail, 14, GREY)
        detail_text.move_to([0, y - 0.15, 0]).align_to(name_text, LEFT)
        return VGroup(frame, badge, digit, name_text, detail_text)

    def make_link(self, start, end):
        tip = Triangle(fill_color=LIGHT, fill_opacity=1, stroke_width=0).scale(0.06).rotate(PI)
        tip.move_to(end + UP * 0.05)
        line = Line(start, end + UP * 0.08, stroke_color=LIGHT, stroke_width=2.5)
        return VGroup(line, tip)

    def box_style(self, index, state):
        """Animations that switch a box to idle, active, done or network colours."""
        frame, badge = self.boxes[index][0], self.boxes[index][1]
        stroke, fill, dot = {
            "active": (ACCENT, ACCENT_SOFT, ACCENT),
            "done": (DONE, DONE_SOFT, DONE),
            "nn": (NN, NN_SOFT, NN),
            "idle": (LIGHT, WHITE, LIGHT),
        }[state]
        return [frame.animate.set_stroke(stroke, width=2.5 if state in ("active", "nn") else 1.5).set_fill(fill),
                badge.animate.set_fill(dot)]

    def activate(self, index):
        """Pulse down the link into the next box and light it up."""
        if index > 0:
            self.play(*self.box_style(index - 1, "done"), run_time=0.4)
            line = self.links[index - 1][0]
            pulse = Dot(radius=0.07, color=ACCENT).move_to(line.get_start())
            self.add(pulse)
            self.play(MoveAlongPath(pulse, line), self.links[index - 1].animate.set_color(DONE), run_time=0.5)
            self.remove(pulse)
        self.play(*self.box_style(index, "active"), run_time=0.4)

    # Panel header, counter and caption

    def set_panel(self, tag, caption, colour=ACCENT):
        new_tag = text(tag.upper(), 15, colour, BOLD).move_to([0, 2.32, 0]).align_to([PANEL_LEFT + 0.3, 0, 0], LEFT)
        new_caption = text(caption, 17, INK)
        if new_caption.width > PANEL_RIGHT - PANEL_LEFT - 0.6:
            # Split long captions into two centred lines
            words = caption.split()
            cut = min(range(1, len(words)), key=lambda k: abs(len(" ".join(words[:k])) - len(caption) / 2))
            new_caption = VGroup(text(" ".join(words[:cut]), 17, INK), text(" ".join(words[cut:]), 17, INK))
            new_caption.arrange(DOWN, buff=0.1)
        new_caption.move_to([(PANEL_LEFT + PANEL_RIGHT) / 2, -3.36, 0])
        self.play(FadeOut(self.tag), FadeOut(self.caption), FadeOut(self.counter), FadeIn(new_tag, shift=RIGHT * 0.1),
                  FadeIn(new_caption, shift=UP * 0.1), run_time=0.5)
        self.tag, self.caption, self.counter = new_tag, new_caption, VMobject()

    def counter_text(self, value, unit, colour=ACCENT):
        number = text(value, 30, colour, BOLD)
        label = text(unit, 15, GREY)
        group = VGroup(number, label).arrange(RIGHT, buff=0.12, aligned_edge=DOWN)
        return group.move_to([0, 2.32, 0]).align_to([PANEL_RIGHT - 0.3, 0, 0], RIGHT)

    def set_counter(self, value, unit, colour=ACCENT, animate=True):
        new = self.counter_text(value, unit, colour)
        if animate:
            self.play(FadeOut(self.counter, shift=UP * 0.1), FadeIn(new, shift=UP * 0.1), run_time=0.4)
        else:
            self.remove(self.counter)
            self.add(new)
        self.counter = new

    def count(self, start, end, unit, run_time=1.5):
        """Counter that rolls from start to end."""
        tracker = ValueTracker(start)
        rolling = always_redraw(lambda: self.counter_text(fmt(tracker.get_value()), unit))
        self.remove(self.counter)
        self.add(rolling)
        self.play(tracker.animate.set_value(end), run_time=run_time, rate_func=smooth)
        self.remove(rolling)
        self.counter = self.counter_text(fmt(end), unit)
        self.add(self.counter)

    # Map helpers

    def shape(self, polygon, stroke, width, fill=None, opacity=0.0):
        points = [self.to_scene(x, y) for x, y in polygon.simplify(0.3).exterior.coords[:-1]]
        return Polygon(*points, stroke_color=stroke, stroke_width=width, fill_color=fill or stroke,
                       fill_opacity=opacity)

    def route(self, coords, colour, width=2.2):
        path = VMobject(stroke_color=colour, stroke_width=width)
        path.set_points_as_corners([self.to_scene(x, y) for x, y in coords])
        return path

    # Steps of the planner

    def step_site(self):
        self.activate(0)
        self.set_panel("Step 1  Site and base", "You click the corners of the site and the take-off point on the map.")
        corners = [self.to_scene(x, y) for x, y in self.data["boundary"]]
        outline = DashedVMobject(Polygon(*corners, stroke_color=INK, stroke_width=2), num_dashes=70)
        dots = VGroup(*[Dot(c, radius=0.07, color=ACCENT) for c in corners])
        base_point = self.to_scene(*self.data["base"])
        base = Square(side_length=0.18, fill_color=INK, fill_opacity=1, stroke_width=0).move_to(base_point)
        base_label = text("Base", 15, INK, BOLD).next_to(base, UP, buff=0.1)
        self.play(LaggedStart(*[GrowFromCenter(d) for d in dots], lag_ratio=0.3), run_time=1.2)
        self.play(Create(outline), run_time=1.2)
        self.play(FadeIn(base, scale=2), FadeIn(base_label), run_time=0.6)
        self.set_counter(str(len(corners)), "corners")
        self.wait(1)
        self.outline, self.base = VGroup(outline, dots), VGroup(base, base_label)

    def step_buildings(self):
        self.activate(1)
        self.set_panel("Step 2  Building footprints",
                       "Every building inside the boundary is read from OpenStreetMap and projected to metres.")
        self.footprints = VGroup(*[self.shape(p, "#8E96A1", 0.6, FOOTPRINT, 0.9) for p in self.data["footprints"]])
        self.play(self.outline[1].animate.set_opacity(0), run_time=0.3)
        self.add_foreground_mobject(self.base)
        self.play(LaggedStart(*[FadeIn(f, scale=0.6) for f in self.footprints], lag_ratio=0.03), run_time=2)
        self.count(0, len(self.footprints), "buildings", run_time=1.2)
        self.wait(1.2)

    def step_clearance(self):
        self.activate(2)
        self.set_panel("Step 3  4 m clearance",
                       "Each footprint grows by 4 m. Overlapping zones fuse, and that outline is the path the drone flies.")
        self.clusters = VGroup(*[self.shape(c, INK, 1.4) for c in self.data["clusters"]])
        self.play(LaggedStart(*[Create(c) for c in self.clusters], lag_ratio=0.04), run_time=2.4)
        self.count(len(self.footprints), len(self.clusters), "clusters", run_time=1.2)
        self.wait(1.2)

    def step_groups(self):
        self.activate(3)
        self.set_panel("Step 4  Neighbourhood groups",
                       "Clusters less than 30 m apart join one group (at most 150 m across), so a mission never splits a block.")
        territory = self.data["territory"]
        groups = [[territory[i] for i in sorted(g)] for g in self.data["groups"]]
        animations, links = [], VGroup()
        for n, members in enumerate(groups):
            colour = MISSION_COLOURS[n % len(MISSION_COLOURS)]
            for k in members:
                animations.append(self.clusters[k].animate.set_stroke(colour, width=2).set_fill(colour, 0.28))
            centres = [self.to_scene(*self.data["clusters"][k].centroid.coords[0]) for k in members]
            for a, b in zip(centres, centres[1:]):
                links.add(Line(a, b, stroke_color=colour, stroke_width=2.5))
        self.play(LaggedStart(*animations, lag_ratio=0.02), self.footprints.animate.set_opacity(0.35), run_time=2)
        self.play(Create(links), run_time=0.8)
        self.count(len(self.clusters), len(groups), "groups", run_time=1.0)
        self.wait(1.2)
        self.play(FadeOut(links), run_time=0.4)

    def step_budget(self):
        self.activate(4)
        self.set_panel("Step 5  Battery budget",
                       "Every mission gets the same round-trip distance. 20 % of the battery stays in reserve for landing.")
        budget = self.data["fixed"]["max_mission_distance_m"]
        card = RoundedRectangle(corner_radius=0.2, width=7.4, height=3.2, fill_color=WHITE, fill_opacity=0.97,
                                stroke_color=LIGHT, stroke_width=1.5).move_to([2.55, -0.35, 0])

        # Battery drawing: 80 % planned on top, 20 % reserve at the bottom
        shell = RoundedRectangle(corner_radius=0.08, width=0.9, height=2.0, stroke_color=INK, stroke_width=2.5,
                                 fill_opacity=0).move_to([-0.35, -0.4, 0])
        cap = Rectangle(width=0.34, height=0.12, fill_color=INK, fill_opacity=1, stroke_width=0)
        cap.next_to(shell, UP, buff=0)
        inner_h, bottom = 1.86, shell.get_bottom()[1] + 0.07
        reserve = Rectangle(width=0.76, height=inner_h * 0.2, fill_color=LIGHT, fill_opacity=1, stroke_width=0)
        reserve.move_to([shell.get_x(), bottom + inner_h * 0.1, 0])
        planned = Rectangle(width=0.76, height=inner_h * 0.8, fill_color=DONE, fill_opacity=1, stroke_width=0)
        planned.move_to([shell.get_x(), bottom + inner_h * 0.6, 0])
        planned_label = text("80 % planned", 14, DONE, BOLD).next_to(planned, RIGHT, buff=0.2)
        reserve_label = text("20 % reserve", 14, GREY).next_to(reserve, RIGHT, buff=0.2)

        lines = VGroup(
            text(f"{CRUISE_MPS:g} m/s  ×  {FLIGHT_TIME_MIN} min  ×  60 s  ×  0.8", 22, INK),
            text(f"= {fmt(budget)} m per mission", 28, ACCENT, BOLD),
            text("round trip from the base and back", 15, GREY),
        ).arrange(DOWN, buff=0.22, aligned_edge=LEFT).move_to([3.75, -0.35, 0])

        self.remove_foreground_mobject(self.base)
        self.play(FadeIn(card), FadeOut(self.base),
                  *[m.animate.set_opacity(0.25) for m in (self.footprints, self.clusters)], run_time=0.6)
        self.play(Create(shell), FadeIn(cap), run_time=0.6)
        self.play(GrowFromEdge(reserve, DOWN), FadeIn(reserve_label), run_time=0.6)
        self.play(GrowFromEdge(planned, DOWN), FadeIn(planned_label), run_time=0.9)
        self.play(Write(lines[0]), run_time=1.0)
        self.play(FadeIn(lines[1], shift=UP * 0.1), FadeIn(lines[2]), run_time=0.6)
        self.set_counter(fmt(budget), "m budget")
        self.wait(1.6)
        self.budget_card = VGroup(card, shell, cap, reserve, planned, planned_label, reserve_label, lines)
        self.play(FadeOut(self.budget_card), FadeIn(self.base), run_time=0.5)
        self.add_foreground_mobject(self.base)

    def step_missions(self):
        self.activate(5)
        self.set_panel("Step 6  Mission building",
                       "Groups are added to a mission until the budget is used, then moved to a nearer mission with room.")
        self.play(self.clusters.animate.set_fill(opacity=0).set_stroke(LIGHT, width=1),
                  self.footprints.animate.set_opacity(0.3), run_time=0.6)
        missions = self.data["fixed"]["missions"]
        self.mission_paths = VGroup()
        for n, ((dense, _), mission) in enumerate(zip(self.data["fixed_routes"], missions)):
            path = self.route(dense, MISSION_COLOURS[n % len(MISSION_COLOURS)])
            self.mission_paths.add(path)
            self.set_counter(f"{n + 1} of {len(missions)}", f"missions   {mission['length_m'] / 1000:.3f} km",
                             animate=False)
            self.play(Create(path), run_time=0.75, rate_func=linear)
        self.wait(1.2)

    def step_waypoints(self):
        self.activate(6)
        self.set_panel("Step 7  Waypoints and export",
                       "Douglas-Peucker (3 m) drops points that are not real turns. Every bend of 25 degrees or more is kept.")
        dense, kept = self.data["fixed_routes"][0]
        colour = MISSION_COLOURS[0]
        others = VGroup(*self.mission_paths[1:], self.footprints, self.clusters, self.outline, self.base)
        self.remove_foreground_mobject(self.base)
        self.play(FadeOut(others), run_time=0.6)

        first = self.mission_paths[0]
        points = VGroup(*[Dot(self.to_scene(x, y), radius=0.018, color=colour) for x, y in dense])
        kept_set = {tuple(p) for p in kept}
        focus = VGroup(first, points)
        target = focus.copy().scale_to_fit_height(MAP_BOX[2] - MAP_BOX[3] - 0.2)
        if target.width > 3.8:
            target.scale_to_fit_width(3.8)
        target.move_to([0.55, -0.38, 0])

        self.play(FadeIn(points, lag_ratio=0.002), run_time=1.0)
        self.play(focus.animate.become(target), run_time=1.0)
        self.set_counter(fmt(len(dense)), "path points")
        self.play(FadeOut(VGroup(*[focus[1][i] for i, p in enumerate(dense) if tuple(p) not in kept_set])),
                  *[focus[1][i].animate.scale(2.6).set_fill(WHITE).set_stroke(colour, 1.5)
                    for i, p in enumerate(dense) if tuple(p) in kept_set], run_time=1.4)
        self.set_counter(fmt(len(kept)), "waypoints")
        self.wait(0.6)

        # The exported file
        lines = self.data["waypoint_file"]
        shown = [lines[0]] + lines[1:5] + ["..."] + [lines[-1]]
        rows = VGroup(*[text(self.short_row(r), 13, "#E6E8EB", font=MONO) for r in shown])
        rows.arrange(DOWN, buff=0.12, aligned_edge=LEFT)
        name = text("mission_1.waypoints", 14, "#E8A774", BOLD, MONO)
        code = VGroup(name, rows).arrange(DOWN, buff=0.22, aligned_edge=LEFT)
        card = RoundedRectangle(corner_radius=0.16, width=code.width + 0.5, height=code.height + 0.45,
                                fill_color=CODE_BG, fill_opacity=1, stroke_width=0)
        file_card = VGroup(card, code.move_to(card)).move_to([4.75, 0.05, 0])
        legend = VGroup(
            text("22  take-off", 14, INK), text("16  waypoint", 14, INK),
            text("20  return to launch", 14, INK), text("25  altitude in metres", 14, INK),
        ).arrange(DOWN, buff=0.1, aligned_edge=LEFT).next_to(file_card, DOWN, buff=0.22).align_to(file_card, LEFT)
        self.play(FadeIn(card), FadeIn(name), run_time=0.5)
        self.play(LaggedStart(*[FadeIn(r, shift=RIGHT * 0.15) for r in rows], lag_ratio=0.25), run_time=1.6)
        self.play(FadeIn(legend, lag_ratio=0.2), run_time=0.8)
        self.wait(2.2)
        self.play(FadeOut(file_card), FadeOut(legend), FadeOut(focus), run_time=0.6)

    @staticmethod
    def short_row(row):
        """Keep the columns that matter on screen: index, command, lat, lon, altitude."""
        cells = row.split("\t")
        if len(cells) < 12:
            return row
        return f"{cells[0]:>3} {cells[3]:>3}  {float(cells[8]):.5f}  {float(cells[9]):.5f}  {cells[10]}"

    def show_summary(self):
        self.play(*self.box_style(6, "done"), run_time=0.4)
        fixed = self.data["fixed"]
        waypoints = sum(m["waypoint_count"] for m in fixed["missions"])
        self.set_panel("Result", "Every mission starts and ends at the base and fits the battery budget.", DONE)
        self.mission_paths = VGroup(*[self.route(dense, MISSION_COLOURS[n % len(MISSION_COLOURS)])
                                      for n, (dense, _) in enumerate(self.data["fixed_routes"])])
        self.footprints.set_opacity(0.3)
        self.base[0].set_opacity(1)
        self.play(FadeIn(self.footprints), FadeIn(self.base), run_time=0.5)
        self.play(LaggedStart(*[Create(p) for p in self.mission_paths], lag_ratio=0.15), run_time=2)
        self.set_counter(f"{len(fixed['missions'])}", "missions", DONE)
        chip = self.chip(f"{len(fixed['missions'])} missions    {fixed['total_distance_m'] / 1000:.3f} km"
                         f"    {fmt(waypoints)} waypoints", DONE, DONE_SOFT)
        self.play(FadeIn(chip, shift=UP * 0.15), run_time=0.6)
        self.wait(2.2)
        self.play(FadeOut(chip), FadeOut(self.mission_paths), FadeOut(self.footprints), FadeOut(self.base),
                  run_time=0.7)

    def chip(self, content, colour, fill):
        label = text(content, 19, colour, BOLD)
        frame = RoundedRectangle(corner_radius=0.3, width=label.width + 0.7, height=0.6, fill_color=fill,
                                 fill_opacity=1, stroke_color=colour, stroke_width=1.5)
        return VGroup(frame, label.move_to(frame)).move_to([2.55, -2.35, 0])

    # Battery and wind mode

    def wind_network(self):
        self.play(*self.box_style(4, "nn"), run_time=0.5)
        bridge = Line(self.boxes[4][0].get_right(), [PANEL_LEFT, self.boxes[4][0].get_y(), 0],
                      stroke_color=NN, stroke_width=3)
        self.play(Create(bridge), run_time=0.4)
        self.bridge = bridge
        self.set_panel("Optional  Battery and wind neural network",
                       "For every leg, a network trained on 40 ArduPilot SITL flights predicts the battery charge it uses.",
                       NN)
        leg = self.data["leg"]
        inputs = [
            ("cruise speed", f"{leg[0]:g} m/s"), ("wind speed", f"{leg[1]:g} m/s"),
            ("head-wind", f"{leg[2]:.1f} m/s"), ("cross-wind", f"{leg[3]:.1f} m/s"),
            ("leg length", f"{leg[4]:.0f} m"), ("turn angle", f"{leg[5]:.0f} deg"),
            ("return leg", "no" if leg[6] < 0.5 else "yes"),
        ]
        layer_x = [1.0, 2.75, 4.35, 5.6]
        layer_n = [7, 9, 7, 1]
        layers = []
        for x, n in zip(layer_x, layer_n):
            spacing = 0.46 if n == 7 else 0.36
            ys = [0.25 + (n - 1) * spacing / 2 - k * spacing for k in range(n)]
            layers.append(VGroup(*[Circle(radius=0.11, stroke_color=NN, stroke_width=2, fill_color=WHITE,
                                          fill_opacity=1).move_to([x, y, 0]) for y in ys]))
        edges = VGroup()
        for a, b in zip(layers, layers[1:]):
            group = VGroup(*[Line(p.get_center(), q.get_center(), stroke_color=LIGHT, stroke_width=0.8)
                             for p in a for q in b])
            edges.add(group)
        labels = VGroup()
        for node, (name, value) in zip(layers[0], inputs):
            row = VGroup(text(name, 14, GREY), text(value, 14, INK, BOLD)).arrange(RIGHT, buff=0.12)
            labels.add(row.next_to(node, LEFT, buff=0.18))
        sizes = VGroup(text("64 neurons", 14, NN, BOLD).next_to(layers[1], DOWN, buff=0.18),
                       text("32 neurons", 14, NN, BOLD).next_to(layers[2], DOWN, buff=0.18))

        self.play(FadeIn(labels, lag_ratio=0.1), FadeIn(layers[0]), run_time=1.0)
        self.play(FadeIn(edges), FadeIn(VGroup(*layers[1:])), FadeIn(sizes), run_time=1.0)
        for i, group in enumerate(edges):
            self.play(group.animate.set_stroke(NN, opacity=0.6), layers[i].animate.set_fill(NN, 0.8), run_time=0.45)
            self.play(group.animate.set_stroke(LIGHT, opacity=1), layers[i + 1].animate.set_fill(NN, 0.8),
                      run_time=0.35)
        result = VGroup(text(f"{self.data['leg_mah']:.1f} mAh", 24, NN, BOLD), text("for this leg", 14, GREY))
        result.arrange(DOWN, buff=0.06).next_to(layers[3], RIGHT, buff=0.2)
        self.play(FadeIn(result, shift=LEFT * 0.1), run_time=0.5)
        self.set_counter(f"{self.data['leg_mah']:.1f}", "mAh", NN)
        self.wait(1)

        info = self.data["wind_info"]
        sums = VGroup(
            text(f"mission charge = take-off {self.data['takeoff_mah']:.0f} mAh + sum of all its legs", 17, INK),
            text(f"usable charge = 80 % of {fmt(info['capacity_mah'])} mAh = {fmt(info['usable_mah'])} mAh", 17,
                 NN, BOLD),
        ).arrange(DOWN, buff=0.14).move_to([2.55, -2.35, 0])
        self.play(FadeIn(sums[0], shift=UP * 0.1), run_time=0.6)
        self.play(FadeIn(sums[1], shift=UP * 0.1), run_time=0.6)
        self.wait(2)
        self.play(FadeOut(VGroup(labels, *layers, edges, sizes, result, sums)), run_time=0.6)

    def wind_search(self):
        info = self.data["wind_info"]
        self.set_panel("Optional  Budget search",
                       "Wind 10 m/s from the south-east, 5 m/s cruise. The search narrows the budget until every mission fits in 80 %.",
                       NN)
        header = VGroup(text("budget tried", 14, GREY), text("most demanding mission", 14, GREY))
        header[0].move_to([-0.55, 1.8, 0])
        header[1].move_to([1.35, 1.8, 0], aligned_edge=LEFT)
        bar_left, bar_width = 1.35, 3.2      # bar_width is 100 % of the battery
        limit_x = bar_left + bar_width * 0.8
        limit = DashedLine([limit_x, 1.6, 0], [limit_x, -2.25, 0], stroke_color=ACCENT, stroke_width=2)
        limit_label = text("80 % of the battery", 14, ACCENT, BOLD).next_to(limit, DOWN, buff=0.08)
        self.play(FadeIn(header), Create(limit), FadeIn(limit_label), run_time=0.6)

        rows = VGroup()
        for n, (budget, peak, fits) in enumerate(self.data["search"]):
            y = 1.35 - n * 0.45
            colour = DONE if fits else ACCENT
            budget_text = text(f"{fmt(budget)} m", 17, INK, BOLD).move_to([-0.55, y, 0])
            bar = Rectangle(width=max(bar_width * peak / 100, 0.01), height=0.22, fill_color=colour,
                            fill_opacity=0.85, stroke_width=0)
            bar.move_to([bar_left, y, 0], aligned_edge=LEFT)
            verdict = text(f"{peak:.1f} %  {'fits' if fits else 'too big'}", 14, colour, BOLD)
            verdict.next_to([bar_left + bar_width * 1.2, y, 0], RIGHT, buff=0.12)
            start = bar.copy().stretch_to_fit_width(0.01).align_to(bar, LEFT)
            self.set_counter(fmt(budget), "m tried", NN, animate=False)
            self.play(FadeIn(budget_text, shift=RIGHT * 0.1), run_time=0.25)
            self.play(Transform(start, bar), run_time=0.45)
            self.play(FadeIn(verdict), run_time=0.2)
            rows.add(VGroup(budget_text, start, verdict))
        chosen = info["budget_min"] * 0.8 * WIND_CRUISE_MPS * 60
        highlight = SurroundingRectangle(rows[-1], buff=0.08, corner_radius=0.1, stroke_color=DONE, stroke_width=2.5)
        self.play(Create(highlight), run_time=0.5)
        self.set_counter(fmt(chosen), "m chosen", DONE)
        self.wait(1.8)
        self.play(FadeOut(VGroup(rows, highlight, header, limit, limit_label)), run_time=0.6)

    def wind_result(self):
        wind, windy = self.data["wind"], self.data["windy_fixed"]
        chosen = self.data["wind_info"]["budget_min"] * 0.8 * WIND_CRUISE_MPS * 60
        self.set_panel("Optional  Result in the wind",
                       f"Fixed rule: {len(windy['missions'])} missions of up to {fmt(windy['max_mission_distance_m'])} m, "
                       f"the most demanding one needs {self.data['windy_fixed_peak']:.1f} % of the battery.", NN)
        paths = VGroup(*[self.route(r, MISSION_COLOURS[n % len(MISSION_COLOURS)])
                         for n, r in enumerate(self.data["wind_routes"])])
        self.play(FadeIn(self.footprints), FadeIn(self.base), run_time=0.5)
        self.play(LaggedStart(*[Create(p) for p in paths], lag_ratio=0.15), run_time=2.2)
        self.set_counter(str(len(wind["missions"])), "missions", NN)
        chip = self.chip(f"Network: {len(wind['missions'])} missions of up to {fmt(chosen)} m, all under 80 %",
                         NN, NN_SOFT)
        self.play(FadeIn(chip, shift=UP * 0.15), run_time=0.6)
        self.wait(2.6)
        self.play(FadeOut(VGroup(paths, chip, self.footprints, self.base)), run_time=0.6)

    def outro(self):
        self.play(*self.box_style(4, "done"), self.bridge.animate.set_color(DONE), run_time=0.5)
        self.set_panel("SentryRoute", "Plan your own site: github.com/johnnybmgz-glitch/sentry-route", DONE)
        files = VGroup(text("Find the site", 22, INK, BOLD), text("Click boundary and base", 22, INK, BOLD),
                       text("Launch", 22, INK, BOLD), text("Fly the .waypoints files", 22, INK, BOLD))
        files.arrange(DOWN, buff=0.32, aligned_edge=LEFT).move_to([2.55, -0.35, 0])
        numbers = VGroup(*[text(f"{n}.", 22, DONE, BOLD).next_to(f, LEFT, buff=0.2) for n, f in enumerate(files, 1)])
        self.play(FadeOut(self.counter), LaggedStart(*[FadeIn(VGroup(n, f), shift=RIGHT * 0.15)
                                                       for n, f in zip(numbers, files)], lag_ratio=0.25),
                  run_time=1.4)
        self.wait(3)
