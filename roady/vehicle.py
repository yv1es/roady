from dataclasses import dataclass, replace

import numpy as np

from roady.geometry import box_corners


@dataclass(frozen=True)
class VehicleParams:
    length: float = 4.6
    width: float = 1.9
    wheelbase: float = 2.8
    delta_max: float = 0.55
    ddelta_max: float = 0.8
    acc_min: float = -8.0
    acc_max: float = 3.5
    v_max: float = 40.0

    @property
    def lf(self) -> float:
        return self.wheelbase / 2

    def disc_offsets(self) -> np.ndarray:
        return np.array([-1.0, 0.0, 1.0]) * self.length / 3

    def disc_radius(self) -> float:
        return float(np.hypot(self.length / 6, self.width / 2))


@dataclass(frozen=True)
class BicycleState:
    x: float
    y: float
    psi: float
    v: float
    delta: float = 0.0

    @property
    def pose(self) -> np.ndarray:
        return np.array([self.x, self.y, self.psi])


@dataclass(frozen=True)
class Command:
    acc: float
    ddelta: float


def step_bicycle(state: BicycleState, cmd: Command, params: VehicleParams, dt: float) -> BicycleState:
    acc = float(np.clip(cmd.acc, params.acc_min, params.acc_max))
    ddelta = float(np.clip(cmd.ddelta, -params.ddelta_max, params.ddelta_max))
    delta = float(np.clip(state.delta + ddelta * dt, -params.delta_max, params.delta_max))
    v = float(np.clip(state.v + acc * dt, 0.0, params.v_max))
    v_mid = 0.5 * (state.v + v)
    beta = np.arctan(0.5 * np.tan(delta))
    psi_rate = v_mid * np.cos(beta) * np.tan(delta) / params.wheelbase
    psi_mid = state.psi + 0.5 * psi_rate * dt
    return replace(
        state,
        x=state.x + v_mid * np.cos(psi_mid + beta) * dt,
        y=state.y + v_mid * np.sin(psi_mid + beta) * dt,
        psi=state.psi + psi_rate * dt,
        v=v,
        delta=delta,
    )


def footprint(x: float, y: float, psi: float, params: VehicleParams) -> np.ndarray:
    return box_corners(x, y, psi, params.length, params.width)
