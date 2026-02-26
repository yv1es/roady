from dataclasses import dataclass, field

import numpy as np

from roady.geometry import Polyline, smoothstep

LANE_WIDTH = 3.6


@dataclass
class Lane:
    id: int
    offset: list[tuple[float, float]]
    s_start: float = 0.0
    s_end: float = np.inf
    taper_in: float = 0.0
    taper_out: float = 0.0
    taper_side: int = 1
    dead_end: bool = False
    kind: str = "main"
    width_nominal: float = LANE_WIDTH
    speed_limit: float | None = None  # lane-specific limit (an exit ramp), reached by limit_from
    limit_from: float = -np.inf
    path: np.ndarray = field(default=None, repr=False)

    @property
    def usable_end(self) -> float:
        return self.s_end - 0.85 * self.taper_out if self.dead_end else self.s_end

    def base_offset(self, s):
        s = np.asarray(s, dtype=float)
        d = np.full_like(s, self.offset[0][1])
        for (s0, d0), (s1, d1) in zip(self.offset[:-1], self.offset[1:]):
            d = d + (d1 - d0) * smoothstep((s - s0) / max(s1 - s0, 1e-6))
        return d

    def width(self, s):
        s = np.asarray(s, dtype=float)
        f = np.ones_like(s)
        if self.taper_in > 0:
            f = f * smoothstep((s - self.s_start) / self.taper_in)
        if self.taper_out > 0:
            f = f * smoothstep((self.s_end - s) / self.taper_out)
        inside = (s >= self.s_start) & (s <= self.s_end)
        return np.where(inside, f * self.width_nominal, 0.0)

    def center(self, s):
        return self.base_offset(s) + self.taper_side * (self.width_nominal - self.width(s)) / 2

    def active(self, s, min_width: float = 0.0):
        s = np.asarray(s, dtype=float)
        return (s >= self.s_start) & (s < self.s_end) & (self.width(s) > min_width)


class Road:
    def __init__(self, curvature_profile: list[tuple[float, float]], lanes: list[Lane], speed_limit: float):
        self.speed_limit = speed_limit
        self.ref, self.kappa_samples = build_reference(curvature_profile)
        self.length = self.ref.length
        self.lanes = {lane.id: lane for lane in lanes}
        for lane in lanes:
            lane.s_end = min(lane.s_end, self.length)
            lane.path = self.lane_path(lane)

    def kappa(self, s):
        return np.interp(s, self.ref.s, self.kappa_samples)

    def frenet(self, xy):
        return self.ref.project(xy)

    def world(self, s, d):
        s = np.asarray(s, dtype=float)
        d = np.asarray(d, dtype=float)
        p = self.ref.point_at(s)
        h = self.ref.heading_at(s)
        normal = np.stack([-np.sin(h), np.cos(h)], axis=-1)
        return p + d[..., None] * normal, h

    def lane_path(self, lane: Lane, spacing: float = 1.0) -> np.ndarray:
        s = np.arange(lane.s_start, lane.s_end, spacing)
        s = np.append(s, lane.s_end)
        xy, _ = self.world(s, lane.center(s))
        seg = np.diff(xy, axis=0)
        yaw = np.unwrap(np.arctan2(seg[:, 1], seg[:, 0]))
        yaw = np.append(yaw, yaw[-1])
        return np.column_stack([xy, yaw, s])

    def lanes_at(self, s: float) -> list[Lane]:
        active = [lane for lane in self.lanes.values() if lane.active(s, 0.3)]
        return sorted(active, key=lambda lane: float(lane.center(s)))

    def lane_at(self, s: float, d: float) -> Lane | None:
        best, best_err = None, np.inf
        for lane in self.lanes_at(s):
            err = abs(d - float(lane.center(s)))
            if err < float(lane.width(s)) / 2 and err < best_err:
                best, best_err = lane, err
        return best

    def neighbor(self, lane_id: int, s: float, side: int) -> Lane | None:
        lane = self.lanes[lane_id]
        if not lane.active(s):
            return None
        c, w = float(lane.center(s)), float(lane.width(s))
        edge = c + side * w / 2
        for other in self.lanes_at(s):
            if other.id == lane_id:
                continue
            oc, ow = float(other.center(s)), float(other.width(s))
            if abs(oc - side * ow / 2 - edge) < 0.4 and np.sign(oc - c) == side:
                return other
        return None

    def contains(self, s, d, lane_ids=None, margin: float = 0.0):
        """Point lies inside the given lanes, treating lanes that share an edge as one surface."""
        s = np.asarray(s, dtype=float)
        d = np.asarray(d, dtype=float)
        ids = list(self.lanes) if lane_ids is None else list(lane_ids)
        act = [self.lanes[i].active(s, 0.05) for i in ids]
        lo = [self.lanes[i].center(s) - self.lanes[i].width(s) / 2 for i in ids]
        hi = [self.lanes[i].center(s) + self.lanes[i].width(s) / 2 for i in ids]
        for _ in range(len(ids) - 1):
            for a in range(len(ids)):
                for b in range(len(ids)):
                    touch = act[a] & act[b] & (np.abs(hi[a] - lo[b]) < 0.3)
                    hi[a] = np.where(touch, np.maximum(hi[a], hi[b]), hi[a])
                    lo[b] = np.where(touch, np.minimum(lo[a], lo[b]), lo[b])
        inside = np.zeros(s.shape, dtype=bool)
        for a in range(len(ids)):
            inside |= act[a] & (d >= lo[a] + margin) & (d <= hi[a] - margin)
        return inside


def build_reference(profile: list[tuple[float, float]], step: float = 0.5):
    """Integrate a piecewise-linear curvature profile [(segment_length, curvature_at_end), ...]."""
    s_knots, k_knots = [0.0], [profile[0][1] if profile else 0.0]
    for length, kappa in profile:
        s_knots.append(s_knots[-1] + length)
        k_knots.append(kappa)
    k_knots[0] = 0.0
    s = np.arange(0.0, s_knots[-1] + step, step)
    kappa = np.interp(s, s_knots, k_knots)
    heading = np.concatenate([[0.0], np.cumsum(0.5 * (kappa[1:] + kappa[:-1]) * step)])
    x = np.concatenate([[0.0], np.cumsum(step * np.cos(0.5 * (heading[1:] + heading[:-1])))])
    y = np.concatenate([[0.0], np.cumsum(step * np.sin(0.5 * (heading[1:] + heading[:-1])))])
    return Polyline(np.column_stack([x, y])), kappa
