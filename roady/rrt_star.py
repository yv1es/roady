"""RRT* over Dubins curves in a time-aware, lane-bounded corridor."""

import time
from dataclasses import dataclass, field

import numpy as np

from roady.dubins import dubins_length, dubins_path
from roady.geometry import wrap_angle
from roady.prediction import Forecast, frenet_conflict
from roady.road import Road
from roady.vehicle import VehicleParams


@dataclass
class PlannerConfig:
    iterations: int = 300
    goal_bias: float = 0.2
    lateral_accel: float = 2.5
    min_radius: float = 10.0
    max_radius: float = 260.0
    step: float = 1.0
    min_horizon: float = 45.0
    horizon_time: float = 4.0
    min_goal_distance: float = 12.0
    heading_sigma: float = 0.03
    neighbor_gamma: float = 1.2
    min_neighbor_radius: float = 18.0
    max_detour: float = 1.1
    goal_lateral_tol: float = 0.3
    goal_heading_tol: float = 0.03
    road_margin: float = 0.1
    continuation_time: float = 2.0
    plan_margin: float = 1.0
    keep_margin: float = 0.6
    min_partial_extension: float = 6.0


@dataclass(frozen=True)
class SpeedProfile:
    """Constant acceleration from v0 to v1, then constant speed: maps arc length to arrival time."""

    v0: float
    v1: float
    accel: float = 1.2

    def __post_init__(self):
        object.__setattr__(self, "v0", max(self.v0, 3.0))
        object.__setattr__(self, "v1", max(self.v1, 3.0))

    @property
    def ramp_time(self) -> float:
        return abs(self.v1 - self.v0) / self.accel

    def speed_at(self, t):
        sign = np.sign(self.v1 - self.v0)
        return self.v0 + sign * self.accel * np.minimum(t, self.ramp_time)

    def time_at(self, arc):
        arc = np.asarray(arc, dtype=float)
        if abs(self.v1 - self.v0) < 1e-6:
            return arc / self.v0
        a = np.sign(self.v1 - self.v0) * self.accel
        t1 = self.ramp_time
        s1 = 0.5 * (self.v0 + self.v1) * t1
        ramp = (-self.v0 + np.sqrt(np.maximum(self.v0**2 + 2 * a * np.minimum(arc, s1), 0.0))) / a
        return np.where(arc <= s1, ramp, t1 + (arc - s1) / self.v1)

    def restart(self, v_now: float) -> "SpeedProfile":
        return SpeedProfile(v_now, self.v1, self.accel)


class Node:
    __slots__ = ("pose", "s", "d", "cost", "parent", "edge", "children", "order", "is_goal")

    def __init__(self, pose, s, d):
        self.pose = np.asarray(pose, dtype=float)
        self.s, self.d = float(s), float(d)
        self.cost = 0.0
        self.parent: Node | None = None
        self.edge: np.ndarray | None = None
        self.children: list[Node] = []
        self.order = 0
        self.is_goal = False

    def branch(self) -> np.ndarray:
        pieces, node = [], self
        while node.parent is not None:
            pieces.append(node.edge[1:] if node.parent.parent is not None else node.edge)
            node = node.parent
        return np.vstack(pieces[::-1])


@dataclass
class PlanResult:
    path: np.ndarray | None
    maneuver: np.ndarray | None
    edges: list[tuple[int, np.ndarray]] = field(default_factory=list)
    candidates: list[np.ndarray] = field(default_factory=list)
    nodes: int = 0
    goals: int = 0
    runtime: float = 0.0

    @property
    def success(self) -> bool:
        return self.path is not None


class RRTStar:
    def __init__(self, road: Road, params: VehicleParams, config: PlannerConfig | None = None, seed: int = 0):
        self.road = road
        self.params = params
        self.config = config or PlannerConfig()
        self.rng = np.random.default_rng(seed)

    def turning_radius(self, speed: float) -> float:
        c = self.config
        return float(np.clip(speed**2 / c.lateral_accel, c.min_radius, c.max_radius))

    def plan(
        self, start_pose, profile: SpeedProfile, target_lane: int, corridor: list[int], forecast: Forecast
    ) -> PlanResult:
        c = self.config
        t_start = time.perf_counter()
        self.profile = profile
        self.speed = max(profile.v0, profile.v1)
        # the tightest curve must suit the speed the maneuver starts at, also when slowing down into a gap
        self.radius = self.turning_radius(max(0.8 * profile.v0, min(profile.v1, profile.v0 + 3.0)))
        self.target = self.road.lanes[target_lane]
        self.corridor = corridor
        self.forecast = forecast

        (s0,), (d0,) = self.road.frenet(np.asarray(start_pose[:2]))
        self.s0 = s0
        self.horizon = max(c.min_horizon, c.horizon_time * 0.5 * (profile.v0 + profile.v1))
        self.horizon = min(self.horizon, self.target.s_end - s0 - 1.0)
        root = Node(start_pose, s0, d0)
        self.nodes = [root]
        self.xy = np.zeros((c.iterations + 1, 2))
        self.xy[0] = root.pose[:2]
        self.goals: list[Node] = []
        self.counter = 0

        if self.horizon > c.min_goal_distance:
            for _ in range(c.iterations):
                self._iterate()

        result = PlanResult(path=None, maneuver=None)
        result.edges = sorted((n.order, n.edge[:, :2]) for n in self.nodes[1:])
        result.nodes, result.goals = len(self.nodes), len(self.goals)
        ranked = sorted(self.goals, key=lambda n: n.cost)
        result.candidates = [n.branch() for n in ranked[:8]]
        for goal in ranked:
            maneuver = goal.branch()
            path = self._with_continuation(maneuver, goal.s)
            duration = float(profile.time_at(goal.cost)) + c.continuation_time
            if self.path_is_clear(path, profile, corridor, forecast, duration, c.plan_margin):
                result.maneuver, result.path = maneuver, path
                break
        result.runtime = time.perf_counter() - t_start
        return result

    def path_is_clear(self, path, profile: SpeedProfile, corridor, forecast: Forecast, duration: float, margin: float):
        """Check a path with exact arrival times along the speed profile for the given duration."""
        arc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(path[:, :2], axis=0).T))])
        times = profile.time_at(arc)
        keep = times <= duration
        speeds = profile.speed_at(times[keep])
        return self._valid_prefix(path[keep], times[keep], corridor, speeds, forecast, margin) == keep.sum()

    def _with_continuation(self, maneuver: np.ndarray, s_goal: float) -> np.ndarray:
        lane_path = self.target.path
        tail = lane_path[(lane_path[:, 3] > s_goal + 0.5) & (lane_path[:, 3] < s_goal + 600.0), :3]
        return np.vstack([maneuver, tail])

    def _iterate(self):
        c = self.config
        sample = self._sample()
        if sample is None:
            return
        n = len(self.nodes)
        radius = max(c.min_neighbor_radius, c.neighbor_gamma * self.horizon * np.sqrt(np.log(n + 1) / (n + 1)))
        new = self._choose_parent(sample, radius)
        if new is None:
            return
        self.xy[len(self.nodes)] = new.pose[:2]
        self.nodes.append(new)
        self._mark_goal(new)
        self._rewire(new, radius)

    def _sample(self) -> np.ndarray | None:
        c, road = self.config, self.road
        if self.rng.random() < c.goal_bias:
            s = self.rng.uniform(self.s0 + c.min_goal_distance, self.s0 + self.horizon)
            if not self.target.active(s, self.target.width_nominal * 0.9):
                return None
            return lane_pose(self.target, s)
        s = self.rng.uniform(self.s0 + 3.0, self.s0 + self.horizon)
        lanes = [road.lanes[i] for i in self.corridor if road.lanes[i].active(s, 1.0)]
        if not lanes:
            return None
        lo = min(float(l.center(s) - l.width(s) / 2) for l in lanes)
        hi = max(float(l.center(s) + l.width(s) / 2) for l in lanes)
        d = self.rng.uniform(lo + 1.0, hi - 1.0)
        nearest = min(lanes, key=lambda l: abs(float(l.center(s)) - d))
        pose = lane_pose(nearest, s)
        (xy,), _ = road.world(np.array([s]), np.array([d]))
        return np.array([xy[0], xy[1], pose[2] + self.rng.normal(0.0, c.heading_sigma)])

    def _candidates(self, pose, s, radius):
        n = len(self.nodes)
        dist = np.hypot(*(self.xy[:n] - pose[:2]).T)
        behind = np.array([node.s < s - 2.0 for node in self.nodes])
        idx = np.flatnonzero(behind & (dist < radius))
        if len(idx) == 0:
            pool = np.flatnonzero(behind)
            if len(pool) == 0:
                return []
            idx = pool[np.argsort(dist[pool])[:3]]
        return [(self.nodes[i], dist[i]) for i in idx]

    def _choose_parent(self, pose, radius) -> Node | None:
        c = self.config
        (s,), (d,) = self.road.frenet(pose[:2])
        options = []
        for node, dist in self._candidates(pose, s, radius):
            length = dubins_length(node.pose, pose, self.radius)
            if length <= c.max_detour * dist + 1.0:
                options.append((node.cost + length, node))
        options.sort(key=lambda o: o[0])
        partial = None
        for rank, (_, parent) in enumerate(options[:6]):
            edge, arc, length = dubins_path(parent.pose, pose, self.radius, c.step)
            times = self.profile.time_at(parent.cost + arc)
            valid = self._valid_prefix(edge, times, self.corridor, self.profile.speed_at(times))
            if valid == len(edge):
                return self._attach(parent, edge, length, s, d)
            if rank == 0 and arc[max(valid - 1, 0)] >= c.min_partial_extension:
                partial = (parent, edge[:valid], arc[valid - 1])
        if partial is None:
            return None
        parent, edge, length = partial
        (ps,), (pd,) = self.road.frenet(edge[-1, :2])
        return self._attach(parent, edge, length, ps, pd)

    def _attach(self, parent: Node, edge, length, s, d) -> Node:
        node = Node(edge[-1], s, d)
        node.parent, node.edge = parent, edge
        node.cost = parent.cost + float(length)
        parent.children.append(node)
        self.counter += 1
        node.order = self.counter
        return node

    def _rewire(self, new: Node, radius: float):
        c = self.config
        n = len(self.nodes)
        dist = np.hypot(*(self.xy[:n] - new.pose[:2]).T)
        for i in np.flatnonzero(dist < radius):
            near = self.nodes[i]
            if near is new or near.s < new.s + 2.0 or near.parent is None:
                continue
            length = dubins_length(new.pose, near.pose, self.radius)
            if length > c.max_detour * dist[i] + 1.0 or new.cost + length >= near.cost - 0.05:
                continue
            if self._is_ancestor(near, new):
                continue
            edge, arc, length = dubins_path(new.pose, near.pose, self.radius, c.step)
            times = self.profile.time_at(new.cost + arc)
            if self._valid_prefix(edge, times, self.corridor, self.profile.speed_at(times)) < len(edge):
                continue
            near.parent.children.remove(near)
            delta = new.cost + length - near.cost
            near.parent, near.edge = new, edge
            new.children.append(near)
            self.counter += 1
            near.order = self.counter
            self._shift_cost(near, delta)

    @staticmethod
    def _is_ancestor(candidate: Node, node: Node) -> bool:
        while node is not None:
            if node is candidate:
                return True
            node = node.parent
        return False

    def _shift_cost(self, node: Node, delta: float):
        stack = [node]
        while stack:
            current = stack.pop()
            current.cost += delta
            stack.extend(current.children)

    def _mark_goal(self, node: Node):
        c, lane = self.config, self.target
        if node.s < self.s0 + c.min_goal_distance or not lane.active(node.s, lane.width_nominal * 0.9):
            return
        lateral = abs(node.d - float(lane.center(node.s)))
        heading = abs(float(wrap_angle(node.pose[2] - lane_pose(lane, node.s)[2])))
        if lateral < c.goal_lateral_tol and heading < c.goal_heading_tol:
            node.is_goal = True
            self.goals.append(node)

    def _valid_prefix(self, poses, times, corridor, speeds, forecast=None, margin=None) -> int:
        """Number of leading poses that stay on the corridor and clear every forecast vehicle."""
        p = self.params
        heading = np.column_stack([np.cos(poses[:, 2]), np.sin(poses[:, 2])])
        probes = np.vstack([poses[:, :2], poses[:, :2] + heading * p.length / 2, poses[:, :2] - heading * p.length / 2])
        s_all, d_all = self.road.frenet(probes)
        n = len(poses)
        on_road = self.road.contains(s_all, d_all, corridor, margin=p.width / 2 + self.config.road_margin)
        on_road = on_road.reshape(3, n).all(axis=0)
        s, d = s_all[:n], d_all[:n]
        rel = wrap_angle(poses[:, 2] - self.road.ref.heading_at(s))
        forward = np.abs(rel) < 0.5
        forecast = self.forecast if forecast is None else forecast
        margin = self.config.plan_margin if margin is None else margin
        conflict, _ = frenet_conflict(s, d, rel, speeds, forecast, times, p.length, p.width, margin)
        ok = on_road & forward & ~conflict
        return n if ok.all() else int(np.argmin(ok))


def lane_pose(lane, s: float) -> np.ndarray:
    path = lane.path
    return np.array([np.interp(s, path[:, 3], path[:, i]) for i in range(3)])
