"""Behaviour layer: lane selection, gap seeking and lane changes on top of RRT*, Stanley and ACC."""

from dataclasses import dataclass, replace
from enum import Enum

import numpy as np

from roady.cruise_control import AccDebug, AdaptiveCruiseControl
from roady.geometry import wrap_angle
from roady.prediction import Forecast, SeenVehicle
from roady.road import Road
from roady.rrt_star import PlannerConfig, PlanResult, RRTStar, SpeedProfile, lane_pose
from roady.stanley import StanleyController, StanleyDebug
from roady.vehicle import BicycleState, Command, VehicleParams


class Behavior(str, Enum):
    KEEP_LANE = "keep lane"
    SEEK_GAP = "seek gap"
    CHANGE_LANE = "change lane"


@dataclass
class Route:
    cruise_speed: float
    target_lane: int | None = None
    target_from: float = -np.inf

    def binding(self, s: float) -> bool:
        return self.target_lane is not None and s >= self.target_from


@dataclass(frozen=True)
class DrivingStyle:
    overtake_margin: float = 2.0
    lane_change_cooldown: float = 2.0
    time_headway: float = 1.3
    plan_margin: float = 1.0
    keep_margin: float = 0.6
    lateral_accel: float = 2.5
    gap_headway: float = 0.45
    gap_buffer: float = 2.0
    # foresight; the defaults keep the calm, short-sighted behaviour
    flow_lookahead: float = 90.0
    flow_decel: float = 0.0
    anticipate_decel: float = 0.0
    exit_lead: float = 0.0
    plan_horizon_time: float = 4.0
    # purposeful lane changes: overtake a specific slower vehicle, and do not undo a change without a new reason
    overtake_focus: bool = False
    undo_block: float = 0.0
    # lane discipline: overtake on the left, move back right when that lane lets you keep your speed
    overtake_left_only: bool = False
    keep_right: bool = False
    # gap choice looks this far ahead, exit lane changes are spaced at least this far apart
    gap_preview: float = 0.0
    exit_interval: float = 0.0


LIMIT_DECEL = 1.5  # m/s^2, easing into a lower lane speed limit

CALM = DrivingStyle()
SPORTY = DrivingStyle(
    overtake_margin=0.5,
    lane_change_cooldown=0.3,
    time_headway=0.8,
    plan_margin=0.7,
    keep_margin=0.45,
    lateral_accel=3.5,
    gap_headway=0.3,
    gap_buffer=1.5,
    anticipate_decel=1.2,
    exit_lead=1.3,
    plan_horizon_time=5.0,
    overtake_focus=True,
    undo_block=6.0,
    overtake_left_only=True,
    keep_right=True,
    gap_preview=1.5,
    exit_interval=2.0,
)


@dataclass
class Gap:
    lane: int
    s_rear: float
    s_front: float
    speed: float


@dataclass
class Telemetry:
    behavior: Behavior
    reason: str
    lane: int
    target_lane: int | None
    path: np.ndarray
    maneuver: np.ndarray | None
    plan: PlanResult | None
    plan_time: float
    stanley: StanleyDebug
    acc: AccDebug
    gap: Gap | None
    v_desired: float


class Agent:
    def __init__(
        self,
        road: Road,
        params: VehicleParams,
        route: Route,
        planner: PlannerConfig | None = None,
        seed: int = 0,
        plan_period: float = 0.3,
        stopped_lookahead: float = 160.0,
        dead_end_lookahead: float = 400.0,
        style: DrivingStyle = CALM,
    ):
        self.road = road
        self.params = params
        self.route = route
        self.style = style
        planner = replace(
            planner or PlannerConfig(),
            plan_margin=style.plan_margin,
            keep_margin=style.keep_margin,
            lateral_accel=style.lateral_accel,
            horizon_time=style.plan_horizon_time,
        )
        self.planner = RRTStar(road, params, planner, seed)
        self.stanley = StanleyController(params)
        self.acc = AdaptiveCruiseControl(params, time_headway=style.time_headway)
        self.plan_period = plan_period
        self.stopped_lookahead = stopped_lookahead
        self.dead_end_lookahead = dead_end_lookahead
        self.overtake_margin = style.overtake_margin

        self.behavior = Behavior.KEEP_LANE
        self.reason = "cruise"
        self.lane: int | None = None
        self.target: int | None = None
        self.path_lane: int | None = None
        self.maneuver: np.ndarray | None = None
        self.maneuver_end = 0
        self.last_plan: PlanResult | None = None
        self.last_plan_time = -np.inf
        self.next_plan_time = 0.0
        self.cooldown_until = 0.0
        self.gap: Gap | None = None
        self.corridor: list[int] = []
        self.profile = SpeedProfile(route.cruise_speed, route.cruise_speed)
        self.commit_until = 0.0
        self.committed: int | None = None
        self._speed = 0.0
        self.committed_reason = "overtake"
        self.origin: int | None = None
        self.left_lane: int | None = None
        self.left_at = -np.inf

    def act(self, time: float, ego: BicycleState, vehicles: list[SeenVehicle], dt: float):
        road = self.road
        forecast = Forecast(road, vehicles)
        (s,), (d,) = road.frenet(np.array([ego.x, ego.y]))
        self._speed = ego.v
        found = road.lane_at(s, d)
        if found is not None:
            self.lane = found.id
        elif self.lane is None:
            self.lane = min(road.lanes_at(s), key=lambda l: abs(float(l.center(s)) - d)).id

        if self.behavior == Behavior.CHANGE_LANE:
            self._supervise_change(time, ego, s, d, forecast)
        v_desired = min(self.route.cruise_speed, road.speed_limit)
        here = road.lanes[self.lane]
        if here.speed_limit is not None:
            # slow down gently so the lane's own limit is met where it starts
            ahead = max(0.0, here.limit_from - s)
            v_desired = min(v_desired, float(np.sqrt(here.speed_limit**2 + 2.0 * LIMIT_DECEL * ahead)))
        if self.behavior in (Behavior.KEEP_LANE, Behavior.SEEK_GAP):
            self._follow_lane(self.lane)
            desired, self.reason = self.desired_lane(time, s, self.lane, forecast)
            if desired == self.lane:
                self.behavior, self.target, self.gap = Behavior.KEEP_LANE, None, None
            else:
                self.behavior, self.target = Behavior.SEEK_GAP, desired
                v_desired, self.gap = self.gap_speed(s, self.target, forecast)
                if time >= self.next_plan_time:
                    v_goal = self.gap.speed if self.gap is not None else ego.v
                    self._plan(time, ego, SpeedProfile(ego.v, min(v_goal, v_desired + 3.0)), forecast)
        if self.behavior == Behavior.CHANGE_LANE:
            v_desired = float(self.profile.speed_at(time - self.last_plan_time))
        elif self.style.anticipate_decel > 0.0:
            v_desired = min(v_desired, self.anticipated_speed(s, forecast))
        ddelta, stanley_debug = self.stanley.command(ego, dt)
        acc, acc_debug = self.acc.command(
            ego, road, self.stanley.path, stanley_debug.index, forecast, v_desired, self._stop_distance(s)
        )
        telemetry = Telemetry(
            behavior=self.behavior,
            reason=self.reason,
            lane=self.lane,
            target_lane=self.target,
            path=self.stanley.path,
            maneuver=self.maneuver if self.behavior == Behavior.CHANGE_LANE else None,
            plan=self.last_plan,
            plan_time=self.last_plan_time,
            stanley=stanley_debug,
            acc=acc_debug,
            gap=self.gap if self.behavior == Behavior.SEEK_GAP else None,
            v_desired=v_desired,
        )
        return Command(acc, ddelta), telemetry

    def desired_lane(self, time: float, s: float, lane_id: int, forecast: Forecast) -> tuple[int, str]:
        road = self.road
        if self.route.binding(s) and lane_id != self.route.target_lane:
            target = road.lanes[self.route.target_lane]
            s_ref = max(s, target.s_start + target.taper_in)
            side = int(np.sign(float(target.center(s_ref)) - float(road.lanes[lane_id].center(s_ref))))
            nb = road.neighbor(lane_id, s, side)
            ahead = max(10.0, self.style.exit_lead * self._speed)
            spaced = time - self.left_at >= self.style.exit_interval
            if nb is not None and float(nb.width(s + ahead)) > 0.9 * nb.width_nominal and spaced:
                return nb.id, "prepare exit"
            return lane_id, "wait for exit lane"

        blocked = self.blocked_distance(s, lane_id, forecast)
        if np.isfinite(blocked):
            options = []
            for side in (1, -1):
                nb = road.neighbor(lane_id, s, side)
                if nb is None or nb.kind == "exit":
                    continue
                options.append((self.blocked_distance(s, nb.id, forecast), nb.id))
            options = [o for o in options if o[0] > blocked + 50.0]
            if options:
                why = "lane ends" if road.lanes[lane_id].dead_end else "stopped vehicle"
                return max(options)[1], why

        if time < self.commit_until:
            sides = [road.neighbor(lane_id, s, side) for side in (-1, 1)]
            if any(nb is not None and nb.id == self.committed for nb in sides):
                return self.committed, self.committed_reason
        if self.style.keep_right and not self.route.binding(s) and time >= self.cooldown_until:
            right = road.neighbor(lane_id, s, -1)
            if (
                right is not None
                and right.kind == "main"
                and not np.isfinite(self.blocked_distance(s, right.id, forecast))
            ):
                v_here = self.lane_flow(s, lane_id, forecast)
                v_right = self.lane_flow(s, right.id, forecast)
                beside = forecast.in_lane(road, right.id, (s - 12.0 - 0.6 * self._speed, s + 12.0))
                if len(beside) == 0 and v_right >= v_here - 0.3 and v_right >= self.route.cruise_speed - 3.0:
                    self.committed, self.commit_until = right.id, time + 4.0
                    self.committed_reason = "keep right"
                    return right.id, "keep right"
        if not self.route.binding(s) and time >= self.cooldown_until:
            v_here = self.lane_flow(s, lane_id, forecast)
            if v_here < self.route.cruise_speed - self.overtake_margin:
                jammed = v_here < 6.0
                focus = self.limiting_vehicle(s, lane_id, forecast) if self.style.overtake_focus else None
                if self.style.overtake_focus and focus is None and not jammed:
                    return lane_id, "cruise"
                best, best_v = lane_id, v_here + self.overtake_margin
                sides = (1,) if self.style.overtake_left_only and not jammed else (1, -1)
                for side in sides:
                    nb = road.neighbor(lane_id, s, side)
                    if nb is None or nb.kind != "main" or np.isfinite(self.blocked_distance(s, nb.id, forecast)):
                        continue
                    undo = nb.id == self.left_lane and time - self.left_at < self.style.undo_block
                    if undo and not jammed:
                        continue
                    v_nb = self.lane_flow(s, nb.id, forecast)
                    far = road.neighbor(nb.id, s, side)
                    if far is not None and far.kind == "main" and v_nb >= v_here - 1.0:
                        v_nb = max(v_nb, self.lane_flow(s, far.id, forecast) - 1.0)
                    if v_nb > best_v:
                        best, best_v = nb.id, v_nb
                if best != lane_id:
                    self.committed, self.commit_until = best, time + 4.0
                    if jammed:
                        self.committed_reason = "escape jam"
                    elif focus is not None:
                        self.committed_reason = f"overtake {focus[1]}"
                    else:
                        self.committed_reason = "overtake"
                    return best, self.committed_reason
        return lane_id, "cruise"

    def limiting_vehicle(self, s: float, lane_id: int, forecast: Forecast) -> tuple[int, str] | None:
        """The slower vehicle ahead that holds the ego back in its lane, if there is one."""
        idx = forecast.in_lane(self.road, lane_id, (s + 2.0, s + min(self.style.flow_lookahead, 90.0)))
        idx = idx[forecast.vs[idx] < self.route.cruise_speed - 2.0]
        if len(idx) == 0:
            return None
        k = idx[np.argmin(forecast.s0[idx])]
        return forecast.vehicles[k].id, "truck" if forecast.length[k] > 8.0 else "car"

    def blocked_distance(self, s: float, lane_id: int, forecast: Forecast) -> float:
        lane = self.road.lanes[lane_id]
        dist = lane.usable_end - s if lane.dead_end and lane.usable_end - s < self.dead_end_lookahead else np.inf
        idx = forecast.in_lane(self.road, lane_id, (s, s + self.stopped_lookahead + 30.0))
        lane_s = forecast.s0[idx]
        for k, s_k in zip(idx, lane_s):
            if forecast.vehicles[k].v >= 0.5 or s_k > s + self.stopped_lookahead:
                continue
            # a stationary vehicle with free road ahead is an obstacle; one with a queue ahead is just traffic
            if not np.any((lane_s > s_k + 1.0) & (lane_s < s_k + 25.0)):
                dist = min(dist, s_k - s)
        return dist

    def lane_flow(self, s: float, lane_id: int, forecast: Forecast) -> float:
        """Speed the ego could hold in a lane: leaders slow it down more the closer they are."""
        cruise = self.route.cruise_speed
        idx = forecast.in_lane(self.road, lane_id, (s + 2.0, s + self.style.flow_lookahead))
        if len(idx) == 0:
            return cruise
        if self.style.flow_decel > 0.0:
            return float(min(cruise, self._reachable(s, idx, forecast, self.style.flow_decel).min()))
        reachable = forecast.vs[idx] + 0.2 * np.maximum(forecast.s0[idx] - s - 25.0, 0.0)
        return float(min(cruise, reachable.min()))

    def _reachable(self, s: float, idx: np.ndarray, forecast: Forecast, decel: float) -> np.ndarray:
        """Speed the ego may have now and still settle in behind each vehicle braking at `decel`."""
        vs = np.maximum(forecast.vs[idx], 0.0)
        room = forecast.s0[idx] - s - (forecast.length[idx] + self.params.length) / 2 - 6.0 - self.acc.time_headway * vs
        return np.sqrt(vs**2 + 2.0 * decel * np.maximum(room, 0.0))

    def anticipated_speed(self, s: float, forecast: Forecast) -> float:
        """Ease off early when every reachable lane slows down further ahead, e.g. the tail of a jam."""
        best = 0.0
        lanes = [self.lane] + [nb.id for side in (1, -1) if (nb := self.road.neighbor(self.lane, s, side)) is not None]
        for lane_id in lanes:
            idx = forecast.in_lane(self.road, lane_id, (s + 2.0, s + self.style.flow_lookahead))
            v = (
                self.route.cruise_speed
                if len(idx) == 0
                else self._reachable(s, idx, forecast, self.style.anticipate_decel).min()
            )
            best = max(best, float(v))
        return best

    def gap_speed(self, s: float, lane_id: int, forecast: Forecast) -> tuple[float, Gap | None]:
        """Speed that aligns the ego with the most reachable gap in the target lane."""
        cruise = min(self.route.cruise_speed, self.road.speed_limit)
        idx = forecast.in_lane(self.road, lane_id, (s - 120.0, s + 160.0))
        cars = sorted((forecast.s0[k], forecast.vs[k], forecast.length[k]) for k in idx)
        rear = [(s - 400.0, cruise, 0.0)] + cars
        front = cars + [(s + 400.0, cruise, 0.0)]
        best, best_cost = None, np.inf
        for (sr, vr, lr), (sf, vf, lf) in zip(rear, front):
            speed = 0.5 * (vr + vf) if lr and lf else (vr if lr else vf)
            buffer = self.style.gap_buffer + self.style.gap_headway * speed
            need = self.params.length + 2 * buffer + 4.0
            if sf - sr - (lr + lf) / 2 < need:
                continue
            lo = sr + lr / 2 + self.params.length / 2 + buffer
            hi = sf - lf / 2 - self.params.length / 2 - buffer
            aim = float(np.clip(s, lo, hi))
            # how far off the gap will be in a moment, given how fast it moves relative to the ego
            cost = abs(aim - s + (speed - self._speed) * self.style.gap_preview)
            if cost < best_cost:
                best_cost, best = cost, Gap(lane_id, sr + lr / 2, sf - lf / 2, speed)
                best_aim = aim
        if best is None:
            flow = np.mean([c[1] for c in cars]) if cars else cruise
            return float(min(flow - 2.0, cruise)), None
        v = np.clip(best.speed + 0.35 * (best_aim - s), best.speed - 6.0, best.speed + 4.0)
        return float(np.clip(v, 0.0, cruise * 1.1)), best

    def _stop_distance(self, s: float) -> float:
        lane = self.road.lanes[self.path_lane] if self.behavior != Behavior.CHANGE_LANE else None
        if lane is None or not lane.dead_end:
            return np.inf
        return max(lane.usable_end - s - self.params.length / 2 - 2.0, 0.0)

    def _follow_lane(self, lane_id: int):
        if self.path_lane != lane_id or self.stanley.path is None:
            self.stanley.set_path(self.road.lanes[lane_id].path[:, :3])
            self.path_lane = lane_id
            self.maneuver = None

    def _plan(self, time: float, ego: BicycleState, profile: SpeedProfile, forecast: Forecast) -> bool:
        self.next_plan_time = time + self.plan_period
        corridor = [self.lane, self.target]
        result = self.planner.plan(ego.pose, profile, self.target, corridor, forecast)
        self.last_plan, self.last_plan_time = result, time
        if not result.success:
            return False
        self.stanley.set_path(result.path)
        self.maneuver = result.maneuver
        self.maneuver_end = len(result.maneuver)
        self.corridor = corridor
        self.profile = profile
        self.path_lane = None
        if self.behavior != Behavior.CHANGE_LANE:
            self.origin = self.lane
        self.behavior = Behavior.CHANGE_LANE
        return True

    def _supervise_change(self, time: float, ego: BicycleState, s: float, d: float, forecast: Forecast):
        target = self.road.lanes[self.target]
        index = self.stanley.index or 0
        centered = abs(d - float(target.center(s))) < 0.5
        aligned = abs(float(wrap_angle(ego.psi - lane_pose(target, s)[2]))) < 0.05
        if self.lane == self.target and (index >= self.maneuver_end - 3 or (centered and aligned)):
            self.behavior, self.reason = Behavior.KEEP_LANE, "lane change done"
            self.left_lane, self.left_at = self.origin, time
            self.cooldown_until = time + self.style.lane_change_cooldown
            self.target, self.commit_until = None, 0.0
            return
        path = self.stanley.path[index:]
        remaining = np.hypot(*np.diff(path[: max(self.maneuver_end - index, 2), :2], axis=0).T).sum()
        profile = self.profile.restart(ego.v)
        duration = float(profile.time_at(remaining)) + self.planner.config.continuation_time
        keep = self.planner.config.keep_margin
        if self.planner.path_is_clear(path, profile, self.corridor, forecast, duration, keep):
            return
        if self._plan(time, ego, profile, forecast):
            return
        self.behavior, self.reason = Behavior.SEEK_GAP, "abort: gap closed"
        self.maneuver = None
