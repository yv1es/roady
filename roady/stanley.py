"""Stanley lateral controller with a PD loop on the steering rate."""

from dataclasses import dataclass

import numpy as np

from roady.geometry import wrap_angle
from roady.vehicle import BicycleState, VehicleParams


@dataclass
class StanleyDebug:
    front_axle: np.ndarray
    nearest: np.ndarray
    cross_track: float
    heading_error: float
    delta_ref: float
    index: int


class StanleyController:
    def __init__(
        self,
        params: VehicleParams,
        gain: float = 2.5,
        softening: float = 3.0,
        preview_time: float = 0.0,
        k_p: float = 5.0,
        k_d: float = 0.3,
    ):
        self.params = params
        self.gain = gain
        self.softening = softening
        self.preview_time = preview_time
        self.k_p = k_p
        self.k_d = k_d
        self.path: np.ndarray | None = None
        self.index: int | None = None
        self.last_error = 0.0

    def set_path(self, path: np.ndarray):
        self.path = np.asarray(path)
        self.index = None

    def _search(self, front: np.ndarray, window: int = 60) -> int:
        if self.index is None:
            self.index = int(np.argmin(np.hypot(*(self.path[:, :2] - front).T)))
        lo = max(self.index - 2, 0)
        hi = min(self.index + window, len(self.path))
        d = np.hypot(*(self.path[lo:hi, :2] - front).T)
        self.index = lo + int(np.argmin(d))
        return self.index

    def front_axle(self, state: BicycleState) -> np.ndarray:
        return np.array([state.x, state.y]) + self.params.lf * np.array([np.cos(state.psi), np.sin(state.psi)])

    def steering_reference(self, state: BicycleState) -> tuple[float, StanleyDebug]:
        front = self.front_axle(state)
        i = self._search(front)
        nearest = self.path[i, :2]
        right = np.array([np.sin(state.psi), -np.cos(state.psi)])
        cross_track = float(np.dot(front - nearest, right))
        preview = min(i + int(round(self.preview_time * state.v)), len(self.path) - 1)
        heading_error = float(wrap_angle(self.path[preview, 2] - state.psi))
        delta = heading_error + np.arctan2(self.gain * cross_track, self.softening + state.v)
        delta += np.arctan(self.params.wheelbase * self.curvature(i))
        delta = float(np.clip(delta, -self.params.delta_max, self.params.delta_max))
        return delta, StanleyDebug(front, nearest, cross_track, heading_error, delta, i)

    def curvature(self, i: int, span: int = 3) -> float:
        a, b = max(i - span, 0), min(i + span, len(self.path) - 1)
        if b <= a:
            return 0.0
        dyaw = wrap_angle(self.path[b, 2] - self.path[a, 2])
        ds = np.hypot(*(self.path[b, :2] - self.path[a, :2]))
        return float(dyaw / max(ds, 1e-3))

    def command(self, state: BicycleState, dt: float) -> tuple[float, StanleyDebug]:
        delta_ref, debug = self.steering_reference(state)
        error = delta_ref - state.delta
        ddelta = self.k_p * error + self.k_d * (error - self.last_error) / dt
        self.last_error = error
        return float(np.clip(ddelta, -self.params.ddelta_max, self.params.ddelta_max)), debug

    def remaining(self) -> float:
        if self.path is None or self.index is None:
            return 0.0
        seg = np.diff(self.path[self.index :, :2], axis=0)
        return float(np.hypot(*seg.T).sum()) if len(seg) else 0.0
