"""Perceived vehicles in road coordinates and their constant-velocity forecast."""

from dataclasses import dataclass

import numpy as np

from roady.geometry import box_corners, wrap_angle
from roady.road import Road


@dataclass(frozen=True)
class SeenVehicle:
    id: int
    x: float
    y: float
    psi: float
    v: float
    length: float
    width: float


class Forecast:
    """Vectorised forecast of every perceived vehicle: s(t) = s0 + vs t, d(t) = d0 + vd min(t, t_lat)."""

    def __init__(self, road: Road, vehicles: list[SeenVehicle], lateral_horizon: float = 1.5):
        self.vehicles = vehicles
        self.lateral_horizon = lateral_horizon
        n = len(vehicles)
        self.ids = np.array([v.id for v in vehicles], dtype=int)
        self.length = np.array([v.length for v in vehicles]).reshape(n)
        self.width = np.array([v.width for v in vehicles]).reshape(n)
        if n == 0:
            self.s0 = self.d0 = self.vs = self.vd = np.zeros(0)
            return
        xy = np.array([[v.x, v.y] for v in vehicles])
        self.s0, self.d0 = road.frenet(xy)
        rel = wrap_angle(np.array([v.psi for v in vehicles]) - road.ref.heading_at(self.s0))
        speed = np.array([v.v for v in vehicles])
        self.vs = speed * np.cos(rel)
        self.vd = speed * np.sin(rel)

    def __len__(self):
        return len(self.vehicles)

    def at(self, t):
        t = np.asarray(t, dtype=float)[..., None]
        s = self.s0 + self.vs * t
        d = self.d0 + self.vd * np.minimum(t, self.lateral_horizon)
        return s, d

    def boxes(self, inflate: float = 0.0) -> list[np.ndarray]:
        return [box_corners(v.x, v.y, v.psi, v.length + 2 * inflate, v.width + 2 * inflate) for v in self.vehicles]

    def in_lane(self, road: Road, lane_id: int, s_range=(-np.inf, np.inf), slack: float = 0.5) -> np.ndarray:
        lane = road.lanes[lane_id]
        mask = (self.s0 >= s_range[0]) & (self.s0 <= s_range[1]) & lane.active(self.s0)
        half = (lane.width(self.s0) + self.width) / 2 - slack
        return np.flatnonzero(mask & (np.abs(self.d0 - lane.center(self.s0)) < half))


def frenet_conflict(
    ego_s, ego_d, ego_rel_heading, ego_v, forecast: Forecast, t, ego_length: float, ego_width: float, margin: float
):
    """Boolean (K,) array: does the ego pose k at time t[k] conflict with any forecast vehicle?

    A positive margin scales a speed-dependent longitudinal buffer, so the ego never ends up
    tailgating a vehicle or cutting in front of one too tightly. Zero means bare contact.
    """
    if len(forecast) == 0:
        return np.zeros(np.shape(ego_s), dtype=bool), None
    s_o, d_o = forecast.at(t)
    ds = ego_s[:, None] - s_o
    dd = np.abs(ego_d[:, None] - d_o)
    lateral = (forecast.width + ego_width) / 2 + np.abs(np.sin(ego_rel_heading))[:, None] * ego_length / 2
    ego_v = np.broadcast_to(np.asarray(ego_v, dtype=float), np.shape(ego_s))[:, None]
    behind = 0.3 + margin * (1.5 + 0.35 * ego_v)
    ahead = 0.3 + margin * (1.5 + 0.35 * forecast.vs + 1.0 * np.maximum(forecast.vs - ego_v, 0.0))
    lateral = lateral + 0.15 + 0.2 * min(margin, 1.0)
    half_len = (forecast.length + ego_length) / 2
    hit = (dd < lateral) & (ds > -half_len - behind) & (ds < half_len + ahead)
    return hit.any(axis=1), hit
