"""Ray-based adaptive cruise control with forecast collision checks."""

from dataclasses import dataclass, field

import numpy as np

from roady.geometry import wrap_angle
from roady.prediction import Forecast, frenet_conflict
from roady.road import Road
from roady.vehicle import BicycleState, VehicleParams


@dataclass
class AccDebug:
    rays: list[np.ndarray] = field(default_factory=list)
    hit: np.ndarray | None = None
    gap: float = np.inf
    lead_id: int | None = None
    lead_speed: float = 0.0
    v_ref: float = 0.0
    collision_time: float | None = None
    collision_id: int | None = None
    acc: float = 0.0


class AdaptiveCruiseControl:
    def __init__(
        self,
        params: VehicleParams,
        time_headway: float = 1.3,
        standstill: float = 6.0,
        ray_range: float = 90.0,
        k_gap: float = 0.3,
        k_speed: float = 1.2,
        forecast_horizon: float = 3.0,
    ):
        self.params = params
        self.time_headway = time_headway
        self.standstill = standstill
        self.ray_range = ray_range
        self.k_gap = k_gap
        self.k_speed = k_speed
        self.forecast_horizon = forecast_horizon

    def cast_rays(self, state: BicycleState, path: np.ndarray, start_index: int) -> list[np.ndarray]:
        """Three rays from the front bumper (left, centre, right) that bend along the tracked path."""
        ahead = path[start_index:]
        seg = np.hypot(*np.diff(ahead[:, :2], axis=0).T)
        arc = np.concatenate([[0.0], np.cumsum(seg)])
        ahead = ahead[arc <= self.ray_range]
        arc = arc[: len(ahead)]
        normal = np.column_stack([-np.sin(ahead[:, 2]), np.cos(ahead[:, 2])])
        heading = np.array([np.cos(state.psi), np.sin(state.psi)])
        left = np.array([-heading[1], heading[0]])
        bumper = np.array([state.x, state.y]) + heading * self.params.length / 2
        blend = np.clip(arc / 12.0, 0.0, 1.0)[:, None]
        rays = []
        for offset in (self.params.width / 2 - 0.1, 0.0, -self.params.width / 2 + 0.1):
            start = bumper + left * offset
            along = ahead[:, :2] + normal * offset
            straight = start + heading * arc[:, None]
            rays.append((1 - blend) * straight + blend * along)
        return rays

    def first_hit(self, ray: np.ndarray, forecast: Forecast):
        best = (np.inf, None, None)
        seg = np.hypot(*np.diff(ray, axis=0).T)
        arc = np.concatenate([[0.0], np.cumsum(seg)])
        for k, v in enumerate(forecast.vehicles):
            c, s = np.cos(v.psi), np.sin(v.psi)
            rel = ray - np.array([v.x, v.y])
            lon = rel @ np.array([c, s])
            lat = rel @ np.array([-s, c])
            inside = (np.abs(lon) <= v.length / 2 + 0.2) & (np.abs(lat) <= v.width / 2 + 0.2)
            if inside.any():
                i = int(np.argmax(inside))
                if arc[i] < best[0]:
                    best = (arc[i], k, i)
        return best

    def command(
        self,
        state: BicycleState,
        road: Road,
        path: np.ndarray,
        path_index: int,
        forecast: Forecast,
        v_desired: float,
        stop_distance: float = np.inf,
    ) -> tuple[float, AccDebug]:
        debug = AccDebug()
        rays = self.cast_rays(state, path, path_index)
        gap, lead, lead_v, hit_point = np.inf, None, 0.0, None
        for ray in rays:
            dist, k, i = self.first_hit(ray, forecast)
            if dist < gap:
                gap, lead, hit_point = dist, k, ray[i]
        if lead is not None:
            other = forecast.vehicles[lead]
            lead_v = other.v * np.cos(wrap_angle(other.psi - state.psi))
            debug.lead_id = other.id
        if stop_distance < gap:
            gap, lead_v, hit_point = stop_distance, 0.0, None
        debug.rays = [truncate(ray, gap) for ray in rays]
        debug.gap, debug.lead_speed, debug.hit = gap, lead_v, hit_point

        v = state.v
        v_ref = v_desired
        acc_brake = np.inf
        if np.isfinite(gap):
            desired_gap = self.standstill + self.time_headway * v
            v_ref = min(v_desired, max(lead_v + self.k_gap * (gap - desired_gap), 0.0))
            closing = v - lead_v
            if closing > 0:
                acc_brake = -(closing**2) / (2 * max(gap - self.standstill / 2, 0.5))
        acc = self.k_speed * (v_ref - v)
        if acc_brake < -1.5:
            acc = min(acc, 1.3 * acc_brake)

        t_hit, k_hit, overlap = self.forecast_collision(state, road, path, path_index, forecast)
        if t_hit is not None:
            other = forecast.vehicles[k_hit]
            v_other = other.v * np.cos(wrap_angle(other.psi - state.psi))
            horizon = max(t_hit, 0.3)
            fall_back = -2.0 * (overlap + 1.0) / horizon**2
            match = -max(v - v_other, 0.0) / horizon
            acc = min(acc, fall_back + match)
            debug.collision_time, debug.collision_id = t_hit, other.id

        debug.v_ref = v_ref
        debug.acc = float(np.clip(acc, self.params.acc_min, self.params.acc_max))
        return debug.acc, debug

    def forecast_collision(self, state, road, path, path_index, forecast: Forecast):
        """Roll the ego along its path at constant speed and look for overlaps with forecast vehicles ahead."""
        if len(forecast) == 0 or state.v < 0.5:
            return None, None, 0.0
        times = np.arange(0.0, self.forecast_horizon, 0.1)
        ahead = path[path_index:]
        arc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(ahead[:, :2], axis=0).T))])
        travel = state.v * times
        valid = travel <= arc[-1]
        times, travel = times[valid], travel[valid]
        xy = np.column_stack([np.interp(travel, arc, ahead[:, 0]), np.interp(travel, arc, ahead[:, 1])])
        yaw = np.interp(travel, arc, np.unwrap(ahead[:, 2]))
        xy[0] = (state.x, state.y)
        s, d = road.frenet(xy)
        rel = wrap_angle(yaw - road.ref.heading_at(s))
        p = self.params
        _, hit = frenet_conflict(s, d, rel, state.v, forecast, times, p.length, p.width, margin=0.0)
        if hit is None:
            return None, None, 0.0
        s_o, _ = forecast.at(times)
        hit &= s_o > s[:, None]
        if not hit.any():
            return None, None, 0.0
        k_time, k_vehicle = np.argwhere(hit)[0]
        overlap = s[k_time] - s_o[k_time, k_vehicle] + (p.length + forecast.length[k_vehicle]) / 2
        return float(times[k_time]), int(k_vehicle), float(overlap)


def truncate(polyline: np.ndarray, length: float) -> np.ndarray:
    arc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(polyline, axis=0).T))])
    return polyline[: int(np.searchsorted(arc, length)) + 1]
