from dataclasses import dataclass, field

import numpy as np

from roady.agent import CALM, Agent, DrivingStyle, Route, Telemetry
from roady.geometry import boxes_overlap, wrap_angle
from roady.prediction import SeenVehicle
from roady.road import Road
from roady.rrt_star import PlannerConfig, lane_pose
from roady.traffic import Body, TrafficCar, TrafficModel
from roady.vehicle import BicycleState, VehicleParams, footprint, step_bicycle


@dataclass
class Scenario:
    name: str
    title: str
    subtitle: str
    road: Road
    route: Route
    ego_lane: int
    ego_s: float
    ego_v: float
    cars: list[TrafficCar]
    finish_s: float
    finish_lane: int | None = None
    duration: float = 45.0
    seed: int = 0
    planner: PlannerConfig = field(default_factory=PlannerConfig)
    inflow: dict[int, tuple[float, float]] = field(default_factory=dict)
    make_car: object = None
    highlight: tuple[float, float] = (0.0, 14.0)
    style: DrivingStyle = CALM
    view_width: float = 64.0
    slowdown: tuple[float, float, float, float] | None = None
    playback: tuple[tuple[float, float], ...] = ()
    inflow_start: dict[int, float] = field(default_factory=dict)


@dataclass(frozen=True)
class CarSnapshot:
    id: int
    x: float
    y: float
    psi: float
    v: float
    length: float
    width: float
    kind: str
    stopped: bool
    signal: int


@dataclass
class Frame:
    time: float
    ego: BicycleState
    ego_s: float
    cars: list[CarSnapshot]
    telemetry: Telemetry


@dataclass
class Outcome:
    status: str
    time: float
    lane_changes: int = 0
    min_gap: float = np.inf
    mean_speed: float = 0.0

    @property
    def success(self) -> bool:
        return self.status == "success"


class Simulation:
    def __init__(self, scenario: Scenario, dt: float = 1 / 30, params: VehicleParams | None = None):
        self.scenario = scenario
        self.dt = dt
        self.params = params or VehicleParams()
        road = scenario.road
        self.road = road
        x, y, psi = lane_pose(road.lanes[scenario.ego_lane], scenario.ego_s)
        self.ego = BicycleState(x, y, psi, scenario.ego_v)
        self.traffic = TrafficModel(
            road,
            list(scenario.cars),
            np.random.default_rng(scenario.seed),
            inflow=scenario.inflow,
            make_car=scenario.make_car,
            slowdown=scenario.slowdown,
            inflow_start=scenario.inflow_start,
        )
        self.agent = Agent(
            road, self.params, scenario.route, scenario.planner, seed=scenario.seed, style=scenario.style
        )
        self.time = 0.0

    def ego_body(self) -> tuple[Body, float]:
        (s,), (d,) = self.road.frenet(np.array([self.ego.x, self.ego.y]))
        rel = float(wrap_angle(self.ego.psi - self.road.ref.heading_at(s)))
        agent = self.agent
        wants = agent.target if agent.behavior.value in ("seek gap", "change lane") else None
        merging = agent.target if agent.behavior.value == "change lane" else None
        return Body(-1, s, d, self.ego.v * np.cos(rel), self.params.length, self.params.width, wants, merging), s

    def perceive(self) -> list[SeenVehicle]:
        ego_xy = np.array([self.ego.x, self.ego.y])
        out = []
        for c in self.traffic.active():
            if np.hypot(c.x - ego_xy[0], c.y - ego_xy[1]) < 220.0:
                out.append(SeenVehicle(c.id, c.x, c.y, c.psi, c.v, c.length, c.width))
        return out

    def snapshot(self) -> list[CarSnapshot]:
        out = []
        for c in self.traffic.active():
            signal = 0
            if c.target_lane is not None:
                signal = int(np.sign(float(self.road.lanes[c.target_lane].center(c.s)) - c.d))
            out.append(CarSnapshot(c.id, c.x, c.y, c.psi, c.v, c.length, c.width, c.kind, c.stopped, signal))
        return out

    def collided(self) -> bool:
        ego_box = footprint(self.ego.x, self.ego.y, self.ego.psi, self.params)
        for c in self.traffic.active():
            if np.hypot(c.x - self.ego.x, c.y - self.ego.y) > 12.0:
                continue
            if boxes_overlap(ego_box, footprint(c.x, c.y, c.psi, VehicleParams(length=c.length, width=c.width))):
                return True
        return False

    def off_road(self) -> bool:
        corners = footprint(self.ego.x, self.ego.y, self.ego.psi, self.params)
        s, d = self.road.frenet(corners)
        return not self.road.contains(s, d, margin=-0.25).all()

    def min_gap(self) -> float:
        cars = self.traffic.active()
        if not cars:
            return np.inf
        ego_box = footprint(self.ego.x, self.ego.y, self.ego.psi, self.params)
        best = np.inf
        for c in cars:
            if np.hypot(c.x - self.ego.x, c.y - self.ego.y) > 30.0:
                continue
            other = footprint(c.x, c.y, c.psi, VehicleParams(length=c.length, width=c.width))
            best = min(best, float(np.min(np.hypot(*(ego_box[:, None, :] - other[None, :, :]).reshape(-1, 2).T))))
        return best

    def run(self, on_frame=None) -> tuple[list[Frame], Outcome]:
        sc = self.scenario
        frames: list[Frame] = []
        outcome = None
        lane_changes, prev_lane, speeds, min_gap = 0, None, [], np.inf
        steps = int(round(sc.duration / self.dt))
        for _ in range(steps):
            body, s = self.ego_body()
            cmd, telemetry = self.agent.act(self.time, self.ego, self.perceive(), self.dt)
            if prev_lane is not None and telemetry.lane != prev_lane:
                lane_changes += 1
            prev_lane = telemetry.lane
            frame = Frame(self.time, self.ego, s, self.snapshot(), telemetry)
            frames.append(frame)
            if on_frame is not None:
                on_frame(frame)

            self.traffic.step(self.dt, self.time, body)
            if len(frames) % 15 == 0:
                self.traffic.maintain(s, self.time)
            self.ego = step_bicycle(self.ego, cmd, self.params, self.dt)
            self.time += self.dt
            speeds.append(self.ego.v)
            min_gap = min(min_gap, self.min_gap())

            if self.collided():
                outcome = "collision"
            elif self.off_road():
                outcome = "off road"
            else:
                _, s = self.ego_body()
                lane = self.agent.lane
                if s >= sc.finish_s and (sc.finish_lane is None or lane == sc.finish_lane):
                    outcome = "success"
            if outcome:
                break
        result = Outcome(outcome or "timeout", self.time, lane_changes, min_gap, float(np.mean(speeds)))
        return frames, result
