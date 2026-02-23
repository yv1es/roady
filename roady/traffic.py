from dataclasses import dataclass, field

import numpy as np

from roady.geometry import smoothstep, wrap_angle
from roady.road import Road


@dataclass
class Driver:
    v0: float
    T: float = 1.3
    a_max: float = 1.6
    b_comf: float = 2.0
    s0: float = 2.5
    politeness: float = 0.25
    b_safe: float = 3.5
    threshold: float = 0.25
    cooperative: bool = False
    yield_below: float = np.inf


@dataclass
class TrafficCar:
    id: int
    lane: int
    s: float
    v: float
    driver: Driver
    length: float = 4.6
    width: float = 1.9
    kind: str = "car"
    stopped: bool = False
    brake_until: float = -np.inf
    d: float = 0.0
    x: float = 0.0
    y: float = 0.0
    psi: float = 0.0
    acc: float = 0.0
    target_lane: int | None = None
    lc_progress: float = 0.0
    lc_from_d: float = 0.0
    lc_length: float = 60.0
    next_decision: float = 0.0
    finished: bool = False
    wants_lane: int | None = None


@dataclass
class Body:
    """Anything a traffic driver reacts to, expressed in road coordinates."""

    id: int
    s: float
    d: float
    v: float
    length: float
    width: float
    wants_lane: int | None = None
    merging_into: int | None = None


def idm(v: float, driver: Driver, gap: float, v_lead: float) -> float:
    free = 1.0 - (v / max(driver.v0, 0.1)) ** 4
    if not np.isfinite(gap):
        return driver.a_max * free
    s_star = driver.s0 + max(0.0, v * driver.T + v * (v - v_lead) / (2 * np.sqrt(driver.a_max * driver.b_comf)))
    return driver.a_max * (free - (s_star / max(gap, 0.1)) ** 2)


@dataclass
class TrafficModel:
    road: Road
    cars: list[TrafficCar]
    rng: np.random.Generator = field(default_factory=lambda: np.random.default_rng(0))
    max_decel: float = 9.0
    inflow: dict[int, tuple[float, float]] = field(default_factory=dict)
    make_car: object = None
    slowdown: tuple[float, float, float, float] | None = None
    slowdown_decel: float = 4.5
    inflow_start: dict[int, float] = field(default_factory=dict)

    def __post_init__(self):
        for car in self.cars:
            car.d = float(self.road.lanes[car.lane].center(car.s))
            car.next_decision = float(self.rng.uniform(0.5, 1.5))
            self._update_pose(car)

    def add(self, car: TrafficCar):
        car.d = float(self.road.lanes[car.lane].center(car.s))
        self._update_pose(car)
        self.cars.append(car)

    def maintain(
        self, ego_s: float, time: float = 0.0, behind: float = 170.0, ahead: float = 210.0, forget: float = 260.0
    ):
        """Keep the neighbourhood of the ego populated: spawn out of view, forget cars far behind."""
        for car in self.active():
            if car.s < ego_s - forget:
                car.finished = True
        if self.make_car is None:
            return
        cars = self.active()
        for lane_id, (speed, spacing) in self.inflow.items():
            if time < self.inflow_start.get(lane_id, 0.0):
                continue
            lane = self.road.lanes[lane_id]
            for s_spawn in (ego_s - behind, ego_s + ahead):
                if not lane.active(s_spawn, lane.width_nominal * 0.95) or s_spawn > lane.usable_end - 250.0:
                    continue
                near = [
                    c
                    for c in cars
                    if abs(c.s - s_spawn) < spacing * self.rng.uniform(0.8, 1.2)
                    and abs(c.d - float(lane.center(c.s))) < 2.5
                ]
                stopped_ahead = [
                    c
                    for c in cars
                    if c.stopped and abs(c.d - float(lane.center(c.s))) < 2.0 and -10.0 < c.s - s_spawn < 120.0
                ]
                if near or stopped_ahead:
                    continue
                car = self.make_car(lane_id, s_spawn, speed * self.rng.uniform(0.95, 1.05))
                car.next_decision = 0.0
                self.add(car)

    def active(self) -> list[TrafficCar]:
        return [c for c in self.cars if not c.finished]

    def bodies(self, ego: Body | None) -> list[Body]:
        out = [Body(c.id, c.s, c.d, c.v, c.length, c.width, c.wants_lane, c.target_lane) for c in self.active()]
        if ego is not None:
            out.append(ego)
        return out

    def occupies(self, body: Body, lane_id: int) -> bool:
        lane = self.road.lanes[lane_id]
        if not lane.active(body.s):
            return False
        if body.merging_into == lane_id:
            return True
        return abs(body.d - float(lane.center(body.s))) < (float(lane.width(body.s)) + body.width) / 2 - 0.5

    def leader(self, s: float, length: float, lane_id: int, bodies: list[Body], self_id: int, lane_end: bool = True):
        best_gap, best_v = np.inf, 0.0
        for b in bodies:
            if b.id == self_id or b.s <= s or b.s - s > 200.0:
                continue
            if self.occupies(b, lane_id):
                gap = b.s - s - (b.length + length) / 2
                if gap < best_gap:
                    best_gap, best_v = gap, b.v
        lane = self.road.lanes[lane_id]
        if lane.dead_end and lane_end:
            gap = lane.usable_end - s - length / 2
            if gap < best_gap:
                best_gap, best_v = gap, 0.0
        return best_gap, best_v

    def follower(self, s: float, length: float, lane_id: int, bodies: list[Body], self_id: int):
        best = None
        best_gap = np.inf
        for b in bodies:
            if b.id == self_id or b.s >= s or s - b.s > 150.0:
                continue
            if self.occupies(b, lane_id):
                gap = s - b.s - (b.length + length) / 2
                if gap < best_gap:
                    best_gap, best = gap, b
        return best, best_gap

    def blocked_ahead(self, car: TrafficCar, lane_id: int, horizon: float = 150.0) -> float:
        """Distance until the lane stops being usable: a dead end or a stopped vehicle."""
        lane = self.road.lanes[lane_id]
        dist = lane.usable_end - car.s if lane.dead_end else np.inf
        for other in self.active():
            if other.stopped and other.id != car.id and 0 < other.s - car.s < horizon:
                if abs(other.d - float(lane.center(other.s))) < 1.0:
                    dist = min(dist, other.s - car.s)
        return dist

    def step(self, dt: float, time: float, ego: Body | None):
        bodies = self.bodies(ego)
        if self.slowdown is not None and ego is not None and time >= self.slowdown[0]:
            self._start_slowdown(time, ego)
        for car in self.active():
            car.acc = 0.0 if car.stopped else self._acceleration(car, bodies)
            if time < car.brake_until:
                car.acc = min(car.acc, -self.slowdown_decel if car.v > 0.6 else -car.v / dt)
            if not car.stopped and car.target_lane is None and time >= car.next_decision:
                car.next_decision = time + float(self.rng.uniform(0.8, 1.4))
                self._consider_lane_change(car, bodies)
        for car in self.active():
            if car.stopped:
                continue
            v_new = max(0.0, car.v + car.acc * dt)
            ds = 0.5 * (car.v + v_new) * dt / max(1.0 - float(self.road.kappa(car.s)) * car.d, 0.5)
            car.v = v_new
            car.s += ds
            if car.target_lane is not None and not (car.lc_progress < 0.7 and self._alongside(car, bodies)):
                car.lc_progress += max(ds, 0.8 * dt) / car.lc_length
                if car.lc_progress >= 1.0:
                    car.lane, car.target_lane = car.target_lane, None
            lane = self.road.lanes[car.lane]
            if car.s >= lane.s_end - 0.5 or car.s >= self.road.length - 1.0:
                car.finished = True
                continue
            self._update_pose(car)

    def _alongside(self, car: TrafficCar, bodies: list[Body]) -> bool:
        """Someone is level with us in the lane we are moving into: hold the lateral move until they have passed."""
        for b in bodies:
            if b.id == car.id or not self.occupies(b, car.target_lane):
                continue
            if abs(b.s - car.s) < (b.length + car.length) / 2 + 2.0:
                return True
        return False

    def _start_slowdown(self, time: float, ego: Body):
        """A sudden slowdown ahead: every car in a stretch in front of the ego brakes to a crawl, then drives on."""
        _, hold, ahead_from, ahead_to = self.slowdown
        for car in self.active():
            if ahead_from < car.s - ego.s < ahead_to:
                car.brake_until = time + hold
        self.slowdown = None

    def _lane_d(self, car: TrafficCar) -> float:
        own = float(self.road.lanes[car.lane].center(car.s))
        if car.target_lane is None:
            return own
        target = float(self.road.lanes[car.target_lane].center(car.s))
        return car.lc_from_d + (target - car.lc_from_d) * float(smoothstep(car.lc_progress))

    def _update_pose(self, car: TrafficCar):
        d_new = self._lane_d(car)
        s_ahead = car.s + 1.0
        if car.target_lane is None:
            dd_ds = float(self.road.lanes[car.lane].center(s_ahead)) - d_new
        else:
            target = float(self.road.lanes[car.target_lane].center(car.s))
            p = float(np.clip(car.lc_progress, 0.0, 1.0))
            dd_ds = (target - car.lc_from_d) * 6.0 * p * (1.0 - p) / car.lc_length
        car.d = d_new
        (xy,), (h,) = self.road.world(np.array([car.s]), np.array([car.d]))
        car.x, car.y = float(xy[0]), float(xy[1])
        car.psi = float(wrap_angle(h + np.arctan(dd_ds)))

    def _acceleration(self, car: TrafficCar, bodies: list[Body]) -> float:
        lanes = [car.lane] + ([car.target_lane] if car.target_lane is not None else [])
        acc = np.inf
        for lane_id in lanes:
            leaving = car.target_lane is not None and lane_id == car.lane
            gap, v_lead = self.leader(car.s, car.length, lane_id, bodies, car.id, lane_end=not leaving)
            acc = min(acc, idm(car.v, car.driver, gap, v_lead))
        if car.driver.cooperative and car.v < car.driver.yield_below:
            acc = min(acc, self._courtesy(car, bodies))
        return float(np.clip(acc, -self.max_decel, car.driver.a_max))

    def _courtesy(self, car: TrafficCar, bodies: list[Body]) -> float:
        """Open a gap for a vehicle next to us that has to move into our lane."""
        acc = np.inf
        for b in bodies:
            if b.wants_lane == car.lane and 0.0 < b.s - car.s < 60.0:
                gap = b.s - car.s - (b.length + car.length) / 2
                a = idm(car.v, car.driver, gap, b.v)
                if a > -car.driver.b_comf:
                    acc = min(acc, a)
        return acc

    def _consider_lane_change(self, car: TrafficCar, bodies: list[Body]):
        road, drv = self.road, car.driver
        lane = road.lanes[car.lane]
        gap, v_lead = self.leader(car.s, car.length, car.lane, bodies, car.id)
        a_now = idm(car.v, drv, gap, v_lead)
        blocked_here = self.blocked_ahead(car, car.lane)
        old_f, old_f_gap = self.follower(car.s, car.length, car.lane, bodies, car.id)

        best_side, best_gain = None, drv.threshold
        car.wants_lane = None
        for side in (-1, 1):
            nb = road.neighbor(car.lane, car.s, side)
            if nb is None or (nb.kind == "exit" and lane.kind != "exit"):
                continue
            if float(nb.width(car.s + car.length)) < nb.width_nominal * 0.95:
                continue
            blocked_there = self.blocked_ahead(car, nb.id)
            if blocked_there < max(blocked_here, 150.0) and blocked_there < 300.0:
                continue
            n_gap, n_v = self.leader(car.s, car.length, nb.id, bodies, car.id)
            new_f, new_f_gap = self.follower(car.s, car.length, nb.id, bodies, car.id)
            if blocked_here < 250.0 and blocked_there > blocked_here:
                car.wants_lane = nb.id
            if n_gap < 2.0 or new_f_gap < 2.0:
                continue
            a_new = idm(car.v, drv, n_gap, n_v)
            gain_followers = 0.0
            if new_f is not None:
                f_drv = Driver(v0=max(new_f.v, 1.0) * 1.2)
                f_old_gap, f_old_v = self.leader(new_f.s, new_f.length, nb.id, bodies, new_f.id)
                a_f_new = idm(new_f.v, f_drv, new_f_gap, car.v)
                if a_f_new < -drv.b_safe:
                    continue
                gain_followers += a_f_new - idm(new_f.v, f_drv, f_old_gap, f_old_v)
            if old_f is not None:
                f_drv = Driver(v0=max(old_f.v, 1.0) * 1.2)
                gain_followers += idm(old_f.v, f_drv, old_f_gap + car.length + gap, v_lead) - idm(
                    old_f.v, f_drv, old_f_gap, car.v
                )
            urgency = 0.0
            if blocked_here < 250.0:
                urgency = 6.0 * (1.0 - blocked_here / 250.0) + 1.0
                car.wants_lane = nb.id
            gain = a_new - a_now + drv.politeness * gain_followers + urgency
            if gain > best_gain:
                best_side, best_gain = nb.id, gain
        if best_side is not None:
            car.wants_lane = None
            car.target_lane = best_side
            car.lc_progress = 0.0
            car.lc_from_d = car.d
            car.lc_length = max(3.2 * car.v, 18.0)
