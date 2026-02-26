"""Top-down, ego-following renderer with planner, controller and ACC overlays."""

import os
import subprocess
import tempfile
from dataclasses import dataclass
from multiprocessing import get_context

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection, PolyCollection

from roady.sim import Frame, Outcome, Scenario

PALETTE = {
    "bg": "#0b0f14",
    "verge": "#11161d",
    "asphalt": "#1c222b",
    "marking": "#c8d0da",
    "edge": "#e6ebf1",
    "car": "#59677a",
    "car_roof": "#3d4757",
    "truck": "#6d6658",
    "stopped": "#ff9f1c",
    "ego": "#2ee6d6",
    "ego_roof": "#139c92",
    "tree": "#86a0ff",
    "candidate": "#e8b04a",
    "path": "#ff4f9a",
    "stanley": "#ff6b6b",
    "ray": "#8fe36b",
    "ray_warn": "#ff5555",
    "gap": "#45e08a",
    "text": "#e6ebf1",
    "muted": "#8692a3",
    "panel": "#121821",
}

STATE_COLORS = {"keep lane": "#5b8def", "seek gap": "#e8b04a", "change lane": "#ff4f9a"}


@dataclass
class View:
    width_m: float = 64.0
    ego_screen_x: float = 0.18
    px: tuple[int, int] = (1920, 1080)
    overlays: str = "full"
    headline: bool = False

    @property
    def height_m(self) -> float:
        return self.width_m * self.px[1] / self.px[0]


def camera_track(scenario: Scenario, frames: list[Frame], tau: float = 1.2):
    road = scenario.road
    xy = np.array([[f.ego.x, f.ego.y] for f in frames])
    s, d = road.frenet(xy)

    def local_mid(si, di):
        centers = [float(l.center(si)) for l in road.lanes_at(si)]
        near = [c for c in centers if abs(c - di) < 9.0]
        return np.mean(near) if near else di

    mid = np.array([local_mid(si, di) for si, di in zip(s, d)])
    d = 0.55 * d + 0.45 * mid
    t = np.array([f.time for f in frames])
    d_smooth = np.empty_like(d)
    d_smooth[0] = d[0]
    for i in range(1, len(d)):
        a = 1.0 - np.exp(-(t[i] - t[i - 1]) / tau)
        d_smooth[i] = d_smooth[i - 1] + a * (d[i] - d_smooth[i - 1])
    # follow the road, not the ego: a slow lane change in a jam can point the car well off the road direction
    center, heading = road.world(s, d_smooth)
    # lateral middle of the carriageway a little ahead, relative to the camera, smoothed like the camera
    mid_road = np.empty_like(d)
    for j, si in enumerate(s):
        sa = si + 20.0
        # only the carriageway the camera is on, so a diverging ramp and the highway do not pull at each other
        lanes = []
        start = road.lane_at(sa, d_smooth[j]) or road.lane_at(si, d_smooth[j])
        if start is not None and start.active(sa):
            lanes = [start]
            for side in (-1, 1):
                nb = road.neighbor(start.id, sa, side)
                while nb is not None and nb not in lanes:
                    lanes.append(nb)
                    nb = road.neighbor(nb.id, sa, side)
        edges = [float(l.center(sa)) + h * float(l.width(sa)) / 2 for l in lanes for h in (-1, 1)]
        mid_road[j] = 0.5 * (min(edges) + max(edges)) - d_smooth[j] if edges else 0.0
    lift = np.empty_like(mid_road)
    lift[0] = mid_road[0]
    for i in range(1, len(d)):
        a = 1.0 - np.exp(-(t[i] - t[i - 1]) / (2 * tau))
        lift[i] = lift[i - 1] + a * (mid_road[i] - lift[i - 1])
    heading = np.unwrap(heading)
    k = max(int(1.0 / max(t[1] - t[0], 1e-3)), 1) if len(t) > 1 else 1
    heading = np.convolve(np.pad(heading, k, mode="edge"), np.ones(2 * k + 1) / (2 * k + 1), mode="valid")
    return center, heading, s, lift


class RoadArt:
    """Pre-sampled lane surfaces and markings in world coordinates."""

    def __init__(self, scenario: Scenario, step: float = 1.0, dash: tuple[float, float] = (3.0, 9.0)):
        road = scenario.road
        self.surfaces, self.solid, self.dashes = [], [], []
        s_all = np.arange(0.0, road.length, step)
        lanes = list(road.lanes.values())
        bounds = {}
        for lane in lanes:
            s = s_all[(s_all >= lane.s_start) & (s_all <= lane.s_end)]
            s = np.append(s, lane.s_end)
            c, w = lane.center(s), lane.width(s)
            left, _ = road.world(s, c + w / 2)
            right, _ = road.world(s, c - w / 2)
            bounds[lane.id] = (s, c - w / 2, c + w / 2, w)
            self.surfaces.append((s, np.vstack([left, right[::-1]])))

        for lane in lanes:
            s, lo, hi, w = bounds[lane.id]
            for edge, side in ((hi, 1), (lo, -1)):
                shared = np.zeros(len(s), dtype=bool)
                for other in lanes:
                    if other.id == lane.id:
                        continue
                    os_, olo, ohi, ow = bounds[other.id]
                    o_edge = np.interp(s, os_, olo if side == 1 else ohi, left=np.nan, right=np.nan)
                    o_w = np.interp(s, os_, ow, left=0.0, right=0.0)
                    shared |= (np.abs(o_edge - edge) < 0.25) & (o_w > 0.3) & (w > 0.3)
                pts, _ = road.world(s, edge)
                visible = w > 0.05
                solid = visible & ~shared
                self._runs(s, pts, solid, self.solid)
                if side == 1:
                    dash_on = (np.mod(s, sum(dash)) < dash[0]) & shared
                    self._runs(s, pts, dash_on, self.dashes)

    @staticmethod
    def _runs(s, pts, mask, out):
        idx = np.flatnonzero(np.diff(np.concatenate([[0], mask.astype(int), [0]])))
        for a, b in zip(idx[::2], idx[1::2]):
            if b - a >= 2:
                out.append((s[a:b].mean(), pts[a:b]))


def _to_camera(points, center, heading):
    c, s = np.cos(-heading), np.sin(-heading)
    p = np.asarray(points) - center
    return np.stack([c * p[..., 0] - s * p[..., 1], s * p[..., 0] + c * p[..., 1]], axis=-1)


def car_shape(length, width, n_corner: int = 5):
    r = min(0.55, width * 0.3)
    hl, hw = length / 2, width / 2
    pts = []
    for cx, cy, a0 in ((hl - r, hw - r, 0), (-hl + r, hw - r, 90), (-hl + r, -hw + r, 180), (hl - r, -hw + r, 270)):
        for a in np.radians(np.linspace(a0, a0 + 90, n_corner)):
            pts.append((cx + r * np.cos(a), cy + r * np.sin(a)))
    return np.array(pts)


def _place(local, x, y, psi):
    c, s = np.cos(psi), np.sin(psi)
    return local @ np.array([[c, s], [-s, c]]) + np.array([x, y])


class Renderer:
    def __init__(self, scenario: Scenario, frames: list[Frame], outcome: Outcome | None, view: View, rates=None):
        self.scenario = scenario
        self.frames = frames
        self.rates = rates if rates is not None else [1.0] * len(frames)
        self.outcome = outcome
        self.view = view
        self.art = RoadArt(scenario)
        self.cam_center, self.cam_heading, self.cam_s, self.cam_lift = camera_track(scenario, frames)
        w, h = view.px
        self.fig = plt.figure(figsize=(w / 100, h / 100), dpi=100, facecolor=PALETTE["bg"])
        self.ax = self.fig.add_axes([0, 0, 1, 1])
        self.hud = self.fig.add_axes([0, 0, 1, 1], facecolor="none")
        self.hud.set_xlim(0, w)
        self.hud.set_ylim(0, h)
        self.hud.axis("off")
        self._setup_minimap()

    def _setup_minimap(self):
        road = self.scenario.road
        start, end = road.ref.point_at(0.0), road.ref.point_at(road.length)
        self.mini_angle = np.arctan2(*(end - start)[::-1])
        self.mini_origin = start
        self.mini = self.fig.add_axes([0.025, 0.085, 0.95, 0.13], facecolor="none")
        self.mini.axis("off")
        polys = [self._mini(poly) for _, poly in self.art.surfaces]
        self.mini.add_collection(PolyCollection(polys, facecolors="#202833", edgecolors="#202833", linewidths=0.6))
        edges = [self._mini(p) for _, p in self.art.solid]
        self.mini.add_collection(LineCollection(edges, colors="#59657a", linewidths=0.6))
        allp = np.vstack(polys)
        lo, hi = allp.min(axis=0) - 10.0, allp.max(axis=0) + 10.0
        box = (0.95 * self.view.px[0], 0.13 * self.view.px[1])
        scale = max((hi[0] - lo[0]) / box[0], (hi[1] - lo[1]) / box[1])
        mid = (lo + hi) / 2
        self.mini.set_xlim(mid[0] - scale * box[0] / 2, mid[0] + scale * box[0] / 2)
        self.mini.set_ylim(mid[1] - scale * box[1] / 2, mid[1] + scale * box[1] / 2)
        sc = self.scenario
        lane = road.lanes[sc.finish_lane] if sc.finish_lane is not None else None
        if lane is not None:
            s = lane.path[:, 3]
            keep = s >= lane.s_start + lane.taper_in
            p = self._mini(lane.path[keep, :2])
            self.mini.plot(p[:, 0], p[:, 1], color=PALETTE["gap"], lw=2.0, alpha=0.6)
        fin_lanes = road.lanes_at(min(sc.finish_s, road.length - 1))
        if fin_lanes:
            lo = min(float(l.center(sc.finish_s) - l.width(sc.finish_s) / 2) for l in fin_lanes)
            hi = max(float(l.center(sc.finish_s) + l.width(sc.finish_s) / 2) for l in fin_lanes)
            if lane is not None:
                lo, hi = float(lane.center(sc.finish_s)) - 2.5, float(lane.center(sc.finish_s)) + 2.5
            pts, _ = road.world(np.array([sc.finish_s, sc.finish_s]), np.array([lo - 3, hi + 3]))
            p = self._mini(pts)
            self.mini.plot(p[:, 0], p[:, 1], color=PALETTE["gap"], lw=2.5)
        self.mini_dynamic = []

    def _mini(self, pts):
        c, s = np.cos(-self.mini_angle), np.sin(-self.mini_angle)
        p = np.asarray(pts) - self.mini_origin
        return np.stack([c * p[..., 0] - s * p[..., 1], s * p[..., 0] + c * p[..., 1]], axis=-1)

    def _draw_minimap(self, f: Frame, i: int):
        for artist in self.mini_dynamic:
            artist.remove()
        self.mini_dynamic = []
        if f.cars:
            p = self._mini(np.array([[c.x, c.y] for c in f.cars]))
            colors = [PALETTE["stopped"] if c.stopped else "#8a97a8" for c in f.cars]
            self.mini_dynamic.append(self.mini.scatter(p[:, 0], p[:, 1], s=4, c=colors, linewidths=0, zorder=3))
        trail = self._mini(np.array([[g.ego.x, g.ego.y] for g in self.frames[: i + 1 : 3]]))
        self.mini_dynamic += self.mini.plot(trail[:, 0], trail[:, 1], color=PALETTE["ego"], lw=1.4, alpha=0.6, zorder=4)
        e = self._mini(np.array([f.ego.x, f.ego.y]))
        self.mini_dynamic.append(
            self.mini.scatter([e[0]], [e[1]], s=60, color=PALETTE["ego"], alpha=0.25, linewidths=0, zorder=5)
        )
        self.mini_dynamic.append(self.mini.scatter([e[0]], [e[1]], s=14, color=PALETTE["ego"], linewidths=0, zorder=6))

    def frame_rgb(self, i: int) -> np.ndarray:
        self.draw(i)
        self.fig.canvas.draw()
        buf = np.asarray(self.fig.canvas.buffer_rgba())
        return buf[..., :3].copy()

    def draw(self, i: int):
        f = self.frames[i]
        v = self.view
        ax = self.ax
        ax.clear()
        ax.set_facecolor(PALETTE["verge"])
        ax.set_aspect("equal")
        ax.axis("off")
        ego_local = _to_camera(np.array([f.ego.x, f.ego.y]), self.cam_center[i], self.cam_heading[i])
        xmin = ego_local[0] - v.ego_screen_x * v.width_m
        ax.set_xlim(xmin, xmin + v.width_m)
        # centre the carriageway in the band between the minimap and the HUD panel, keeping the ego well inside
        yc = float(np.clip(self.cam_lift[i] + 0.03 * v.height_m, -0.22 * v.height_m, 0.22 * v.height_m))
        ax.set_ylim(yc - v.height_m / 2, yc + v.height_m / 2)
        center, heading = self.cam_center[i], self.cam_heading[i]

        def T(points):
            return _to_camera(points, center, heading)

        dots = T(self._ground_dots(center, v.width_m))
        ax.scatter(dots[:, 0], dots[:, 1], s=2.5, color="#1d2530", linewidths=0, zorder=0)
        s_lo, s_hi = self.cam_s[i] - 0.5 * v.width_m - 30, self.cam_s[i] + v.width_m + 30

        surfaces = []
        for s, poly in self.art.surfaces:
            n = len(s)
            keep = (s >= s_lo) & (s <= s_hi)
            if keep.sum() < 2:
                continue
            left, right = poly[:n][keep], poly[n:][::-1][keep]
            surfaces.append(T(np.vstack([left, right[::-1]])))
        ax.add_collection(
            PolyCollection(
                surfaces, facecolors=PALETTE["asphalt"], edgecolors=PALETTE["asphalt"], linewidths=1.0, zorder=1
            )
        )
        solid = [T(p) for sm, p in self.art.solid if s_lo - 400 < sm < s_hi + 400]
        dashes = [T(p) for sm, p in self.art.dashes if s_lo < sm < s_hi]
        ax.add_collection(LineCollection(solid, colors=PALETTE["edge"], linewidths=2.2, alpha=0.85, zorder=2))
        ax.add_collection(LineCollection(dashes, colors=PALETTE["marking"], linewidths=2.0, alpha=0.6, zorder=2))

        full = v.overlays == "full"
        if full:
            self._draw_planner(f, T)
        self._draw_vehicles(f, T)
        if full:
            self._draw_controllers(f, T)
        self._draw_hud(f, i)
        self._draw_minimap(f, i)

    @staticmethod
    def _ground_dots(center, extent, spacing: float = 6.0):
        g = np.arange(-extent, extent, spacing)
        base = np.floor(center / spacing) * spacing
        gx, gy = np.meshgrid(base[0] + g, base[1] + g)
        jitter = np.sin(gx * 12.9898 + gy * 78.233) * 43758.5453
        jx = (jitter - np.floor(jitter) - 0.5) * spacing
        jy = (np.cos(gx * 4.1 + gy * 1.7) * 0.5) * spacing
        return np.column_stack([(gx + jx).ravel(), (gy + jy).ravel()])

    def _draw_planner(self, f: Frame, T):
        tel = f.telemetry
        ax = self.ax
        plan = tel.plan
        if tel.gap is not None:
            lane = self.scenario.road.lanes[tel.gap.lane]
            s = np.linspace(max(tel.gap.s_rear, f.ego_s - 60), min(tel.gap.s_front, f.ego_s + 120), 30)
            if len(s) > 1 and s[-1] > s[0]:
                c, w = lane.center(s), lane.width(s)
                left, _ = self.scenario.road.world(s, c + w / 2 - 0.25)
                right, _ = self.scenario.road.world(s, c - w / 2 + 0.25)
                ax.add_collection(
                    PolyCollection(
                        [T(np.vstack([left, right[::-1]]))],
                        facecolors=PALETTE["gap"],
                        alpha=0.10,
                        edgecolors=PALETTE["gap"],
                        linewidths=1.2,
                        zorder=3,
                    )
                )
        if plan is not None:
            age = f.time - tel.plan_time
            grow = 0.35
            raw = np.exp(-max(age - grow, 0.0) / 2.5)
            fade = max(raw, 0.35)
            if plan.edges and fade > 0.03:
                n_show = int(np.ceil(len(plan.edges) * min(age / grow, 1.0) + 1))
                edges = [T(e) for _, e in plan.edges[:n_show]]
                ax.add_collection(
                    LineCollection(edges, colors=PALETTE["tree"], linewidths=1.3, alpha=0.8 * fade, zorder=4)
                )
                ends = np.array([e[-1] for e in edges])
                ax.scatter(
                    ends[:, 0], ends[:, 1], s=9, color=PALETTE["tree"], alpha=0.95 * fade, zorder=4, linewidths=0
                )
            if plan.candidates and raw > 0.03 and age > grow * 0.5:
                cands = [T(c[:, :2]) for c in plan.candidates[:6]]
                ax.add_collection(
                    LineCollection(
                        cands,
                        colors=PALETTE["candidate"],
                        linewidths=1.3,
                        alpha=0.7 * raw,
                        linestyles=(0, (4, 3)),
                        zorder=5,
                    )
                )
        if tel.maneuver is not None:
            m = T(tel.maneuver[:, :2])
            ax.plot(m[:, 0], m[:, 1], color=PALETTE["path"], lw=7, alpha=0.18, solid_capstyle="round", zorder=6)
            ax.plot(m[:, 0], m[:, 1], color=PALETTE["path"], lw=2.6, alpha=0.95, solid_capstyle="round", zorder=6)

    def _draw_vehicles(self, f: Frame, T):
        ax = self.ax
        blink = (f.time % 0.8) < 0.4
        bodies, colors, roofs, roof_colors, lights, light_colors = [], [], [], [], [], []
        for c in f.cars:
            shape = car_shape(c.length, c.width)
            body = T(_place(shape, c.x, c.y, c.psi))
            bodies.append(body)
            color = PALETTE["truck"] if c.kind == "truck" else PALETTE["car"]
            colors.append(color)
            if c.kind == "truck":
                cab = car_shape(2.2, c.width - 0.2)
                roofs.append(T(_place(cab + np.array([c.length / 2 - 1.3, 0]), c.x, c.y, c.psi)))
                roof_colors.append("#857c6b")
            else:
                roof = car_shape(c.length * 0.42, c.width * 0.78)
                roofs.append(T(_place(roof + np.array([-0.15 * c.length, 0]), c.x, c.y, c.psi)))
                roof_colors.append(PALETTE["car_roof"])
            hl, hw = c.length / 2, c.width / 2
            for side in (1, -1):
                lights.append(T(_place(np.array([[-hl + 0.05, side * (hw - 0.35)]]), c.x, c.y, c.psi))[0])
                light_colors.append("#ff3b3b" if c.v < 0.5 or c.stopped else "#a3262b")
            if c.stopped and blink or (c.signal != 0 and blink):
                sides = (1, -1) if c.stopped else (c.signal,)
                for side in sides:
                    for lon in (hl - 0.2, -hl + 0.2):
                        lights.append(T(_place(np.array([[lon, side * (hw - 0.1)]]), c.x, c.y, c.psi))[0])
                        light_colors.append(PALETTE["stopped"])
        if bodies:
            ax.add_collection(PolyCollection(bodies, facecolors=colors, edgecolors="#0b0f14", linewidths=0.8, zorder=8))
            ax.add_collection(PolyCollection(roofs, facecolors=roof_colors, edgecolors="none", zorder=9))
        ego = f.ego
        p = car_shape(4.6, 1.9)
        glow = T(_place(car_shape(5.6, 2.9), ego.x, ego.y, ego.psi))
        ax.add_collection(PolyCollection([glow], facecolors=PALETTE["ego"], alpha=0.16, edgecolors="none", zorder=8))
        body = T(_place(p, ego.x, ego.y, ego.psi))
        roof = T(_place(car_shape(1.9, 1.5) + np.array([-0.55, 0]), ego.x, ego.y, ego.psi))
        ax.add_collection(
            PolyCollection([body], facecolors=PALETTE["ego"], edgecolors="#0b0f14", linewidths=0.8, zorder=10)
        )
        ax.add_collection(PolyCollection([roof], facecolors=PALETTE["ego_roof"], edgecolors="none", zorder=11))
        tel = f.telemetry
        if tel.target_lane is not None and blink:
            road = self.scenario.road
            side = np.sign(
                float(road.lanes[tel.target_lane].center(f.ego_s)) - float(road.frenet(np.array([ego.x, ego.y]))[1][0])
            )
            for lon in (2.1, -2.1):
                lights.append(T(_place(np.array([[lon, side * 0.85]]), ego.x, ego.y, ego.psi))[0])
                light_colors.append(PALETTE["stopped"])
        for lon in (2.2,):
            for side in (0.6, -0.6):
                lights.append(T(_place(np.array([[lon, side]]), ego.x, ego.y, ego.psi))[0])
                light_colors.append("#f6f3d2")
        if lights:
            lights = np.array(lights)
            ax.scatter(lights[:, 0], lights[:, 1], s=14, c=light_colors, zorder=12, linewidths=0)

    def _draw_controllers(self, f: Frame, T):
        ax = self.ax
        tel = f.telemetry
        acc = tel.acc
        warn = acc.collision_time is not None
        ray_color = PALETTE["ray_warn"] if warn else PALETTE["ray"]
        rays = [T(r) for r in acc.rays if len(r) > 1]
        if rays:
            closeness = 0.0 if not np.isfinite(acc.gap) else float(np.clip(1.0 - acc.gap / 60.0, 0, 1))
            ax.add_collection(
                LineCollection(rays, colors=ray_color, linewidths=1.1, alpha=0.35 + 0.4 * closeness, zorder=13)
            )
        if acc.hit is not None:
            h = T(acc.hit)
            ax.scatter([h[0]], [h[1]], s=60, facecolors="none", edgecolors=ray_color, linewidths=1.6, zorder=14)
            ax.scatter([h[0]], [h[1]], s=10, color=ray_color, zorder=14)
            if len(rays) > 1:
                mid = rays[1][-1]
                ax.text(
                    mid[0],
                    mid[1] + 3.2,
                    f"{acc.gap:4.1f} m",
                    color=ray_color,
                    fontsize=12,
                    ha="center",
                    va="bottom",
                    zorder=15,
                    family="DejaVu Sans Mono",
                )

        st = tel.stanley
        fa, nn = T(st.front_axle), T(st.nearest)
        ax.plot([fa[0], nn[0]], [fa[1], nn[1]], color=PALETTE["stanley"], lw=2.0, zorder=15)
        ax.scatter([nn[0]], [nn[1]], s=28, color=PALETTE["stanley"], zorder=15, linewidths=0)
        ax.scatter(
            [fa[0]], [fa[1]], s=18, facecolors=PALETTE["bg"], edgecolors=PALETTE["stanley"], linewidths=1.4, zorder=16
        )
        path = tel.path
        if path is not None:
            seg = path[st.index : st.index + 14, :2]
            if len(seg) > 1:
                pts = T(seg)
                ax.plot(pts[:, 0], pts[:, 1], color=PALETTE["stanley"], lw=1.2, alpha=0.7, zorder=15)
                look = pts[-1]
                ax.scatter([look[0]], [look[1]], s=22, marker="D", color=PALETTE["stanley"], zorder=15, linewidths=0)

    def _draw_hud(self, f: Frame, i: int):
        hud = self.hud
        for artist in list(hud.patches) + list(hud.texts) + list(hud.lines) + list(hud.collections):
            artist.remove()
        w, h = self.view.px
        tel = f.telemetry
        sc = self.scenario
        mono = "DejaVu Sans Mono"
        if self.view.headline:
            hud.text(48, h - 58, sc.title, color=PALETTE["text"], fontsize=26, weight="bold", va="center")
            hud.text(48, h - 100, sc.subtitle, color=PALETTE["muted"], fontsize=15, va="center")

        px, py, pw, ph = w - 410, h - 300, 362, 252
        hud.add_patch(plt.Rectangle((px, py), pw, ph, color=PALETTE["panel"], alpha=0.82, lw=0))
        hud.text(
            px + 24,
            py + ph - 52,
            f"{f.ego.v * 3.6:5.0f}",
            color=PALETTE["text"],
            fontsize=40,
            weight="bold",
            family=mono,
            va="center",
        )
        hud.text(px + 200, py + ph - 60, "km/h", color=PALETTE["muted"], fontsize=15, va="center")
        state = tel.behavior.value
        sc_col = STATE_COLORS.get(state, PALETTE["text"])
        hud.add_patch(
            matplotlib.patches.FancyBboxPatch(
                (px + 24, py + ph - 122),
                150,
                34,
                boxstyle="round,pad=0,rounding_size=17",
                color=sc_col,
                alpha=0.9,
                lw=0,
            )
        )
        hud.text(
            px + 99,
            py + ph - 105,
            state.upper(),
            color=PALETTE["bg"],
            fontsize=12.5,
            weight="bold",
            ha="center",
            va="center",
        )
        acc = tel.acc
        gap = f"{acc.gap:5.1f} m" if np.isfinite(acc.gap) else "  free"
        rows = [
            ("ACC gap", gap),
            ("set speed", f"{tel.v_desired * 3.6:5.0f} km/h"),
            ("cross-track", f"{tel.stanley.cross_track:+5.2f} m"),
        ]
        if tel.plan is not None:
            rows.append(("RRT* tree", f"{tel.plan.nodes:4d} nodes  {tel.plan.goals:3d} goals"))
        for k, (label, value) in enumerate(rows):
            y = py + ph - 150 - 26 * k
            hud.text(px + 24, y, label, color=PALETTE["muted"], fontsize=12.5, va="center")
            hud.text(px + pw - 24, y, value, color=PALETTE["text"], fontsize=12.5, va="center", ha="right", family=mono)

        if self.view.overlays == "full":
            legend = [
                (PALETTE["tree"], "RRT* tree"),
                (PALETTE["candidate"], "Dubins candidates"),
                (PALETTE["path"], "chosen maneuver"),
                (PALETTE["stanley"], "Stanley cross-track"),
                (PALETTE["ray"], "ACC rays"),
                (PALETTE["gap"], "target gap"),
            ]
            x = 48
            for color, label in legend:
                hud.plot([x, x + 26], [44, 44], color=color, lw=3, solid_capstyle="round")
                hud.text(x + 36, 44, label, color=PALETTE["muted"], fontsize=12.5, va="center")
                x += 56 + 9.6 * len(label)
        if self.rates[i] > 1.01:
            hud.text(
                w - 230,
                44,
                f"{self.rates[i]:g}x speed",
                color=PALETTE["candidate"],
                fontsize=13,
                va="center",
                ha="right",
                family=mono,
            )
        hud.text(
            w - 48,
            44,
            f"t = {f.time:5.1f} s",
            color=PALETTE["muted"],
            fontsize=13,
            va="center",
            ha="right",
            family=mono,
        )

        # a successful run speaks for itself; only a failure gets a banner at the end
        if self.outcome is not None and not self.outcome.success and i >= len(self.frames) - 1 - 45:
            alpha = min(1.0, (i - (len(self.frames) - 46)) / 15)
            hud.text(
                w / 2,
                h - 150,
                self.outcome.status.upper(),
                color=PALETTE["ray_warn"],
                fontsize=30,
                weight="bold",
                ha="center",
                va="center",
                alpha=alpha,
            )


_WORKER = {}


def _render_chunk(args):
    start, stop, out_path, fps = args
    r = _WORKER["renderer"]
    w, h = r.view.px
    cmd = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{w}x{h}",
        "-r",
        str(fps),
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        out_path,
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for i in range(start, stop):
        proc.stdin.write(r.frame_rgb(i).tobytes())
    proc.stdin.close()
    proc.wait()
    return out_path


def render_video(
    scenario,
    frames,
    outcome,
    out_path,
    view: View | None = None,
    fps: int = 30,
    workers: int = 8,
    hold: float = 1.5,
    span=None,
    playback=None,
):
    """Render frames[span] to a 1080p mp4. `playback` lists (sim time, rate) breakpoints to fast-forward dull parts."""
    view = view or View()
    lo, hi = span if span is not None else (0, len(frames))
    hi = min(hi, len(frames))
    if hi < len(frames):
        outcome = None
    index, rates = playback_indices(frames, lo, hi, fps, playback)
    rates += [1.0] * int(hold * fps)
    frames = [frames[k] for k in index] + [frames[hi - 1]] * int(hold * fps)
    renderer = Renderer(scenario, frames, outcome, view, rates)
    _WORKER["renderer"] = renderer
    n = len(frames)
    bounds = np.linspace(0, n, workers + 1).astype(int)
    with tempfile.TemporaryDirectory() as tmp:
        jobs = [
            (a, b, os.path.join(tmp, f"part{k:02d}.mp4"), fps)
            for k, (a, b) in enumerate(zip(bounds[:-1], bounds[1:]))
            if b > a
        ]
        with get_context("fork").Pool(len(jobs)) as pool:
            parts = pool.map(_render_chunk, jobs)
        listing = os.path.join(tmp, "parts.txt")
        with open(listing, "w") as fh:
            fh.writelines(f"file '{p}'\n" for p in parts)
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-loglevel",
                "error",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                listing,
                "-c",
                "copy",
                str(out_path),
            ],
            check=True,
        )
    return out_path


def playback_indices(frames, lo: int, hi: int, fps: int, playback=None):
    """Frame indices for an output at `fps`, advancing sim time faster where the playback rate is above 1."""
    if not playback:
        return list(range(lo, hi)), [1.0] * (hi - lo)
    dt = frames[1].time - frames[0].time
    times, rates = [], []
    t, t_end = frames[lo].time, frames[hi - 1].time
    while t <= t_end + 1e-9:
        rate = next((r for t0, r in reversed(playback) if t >= t0), 1.0)
        times.append(t)
        rates.append(rate)
        t += rate / fps
    index = [min(int(round((tt - frames[0].time) / dt)), hi - 1) for tt in times]
    return index, rates


def make_gif(
    mp4_path, gif_path, width: int = 960, fps: int = 15, start: float = 0.0, duration: float | None = None, max_mb=8.0
):
    """Palette-optimised looping GIF; shrinks the width until it fits the size budget."""
    while True:
        _encode_gif(mp4_path, gif_path, width, fps, start, duration)
        if os.path.getsize(gif_path) <= max_mb * 1e6 or width <= 480:
            return gif_path
        width = int(width * 0.88) // 2 * 2


def _encode_gif(mp4_path, gif_path, width, fps, start, duration):
    trim = ["-ss", str(start)] + (["-t", str(duration)] if duration else [])
    vf = f"fps={fps},scale={width}:-1:flags=lanczos"
    with tempfile.TemporaryDirectory() as tmp:
        palette = os.path.join(tmp, "palette.png")
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-loglevel",
                "error",
                *trim,
                "-i",
                str(mp4_path),
                "-vf",
                f"{vf},palettegen=max_colors=128:stats_mode=diff",
                palette,
            ],
            check=True,
        )
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-loglevel",
                "error",
                *trim,
                "-i",
                str(mp4_path),
                "-i",
                palette,
                "-lavfi",
                f"{vf}[x];[x][1:v]paletteuse=dither=sierra2_4a:diff_mode=rectangle",
                "-loop",
                "0",
                str(gif_path),
            ],
            check=True,
        )
    return gif_path


def save_still(scenario, frames, outcome, index, png_path, view: View | None = None):
    r = Renderer(scenario, frames, outcome, view or View())
    plt.imsave(png_path, r.frame_rgb(index))
    plt.close(r.fig)
