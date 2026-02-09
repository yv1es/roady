import numpy as np

from roady.agent import SPORTY, Route
from roady.road import LANE_WIDTH, Lane, Road
from roady.rrt_star import PlannerConfig
from roady.sim import Scenario
from roady.traffic import Driver, TrafficCar

W = LANE_WIDTH


def main_lane(i: int, **kwargs) -> Lane:
    return Lane(id=i, offset=[(0.0, (i + 0.5) * W)], **kwargs)


class TrafficBuilder:
    def __init__(self, seed: int, courtesy: float = 0.5):
        self.rng = np.random.default_rng(seed)
        self.courtesy = courtesy
        self.cars: list[TrafficCar] = []
        self.next_id = 0

    def car(self, lane, s, v, v0=None, truck=False, stopped=False, register=True, **driver):
        rng = self.rng
        length, width = (12.0, 2.5) if truck else (rng.uniform(4.3, 4.9), rng.uniform(1.8, 1.95))
        coop = rng.random() < self.courtesy
        driver = {"T": rng.uniform(1.0, 1.4), **driver}
        drv = Driver(v0=v0 or v * rng.uniform(1.0, 1.08), cooperative=coop, **driver)
        if truck:
            drv.a_max, drv.T = 0.9, 1.6
        car = TrafficCar(self.next_id, lane, s, 0.0 if stopped else v, drv, length, width)
        car.kind = "truck" if truck else "car"
        car.stopped = stopped
        self.next_id += 1
        if register:
            self.cars.append(car)
        return car

    def free(self, lane, s, radius=18.0):
        return all(c.lane != lane or abs(c.s - s) > radius for c in self.cars)

    def spawner(self, truck_ratio: float = 0.0):
        return lambda lane, s, v: self.car(lane, s, v, truck=self.rng.random() < truck_ratio, register=False)

    def stream(self, lane, s_from, s_to, v, spacing, keep_clear=(), truck_ratio=0.0, jitter=0.35, spread=0.05):
        s = s_from + self.rng.uniform(0, spacing)
        while s < s_to:
            if all(abs(s - c) > r for c, r in keep_clear):
                self.car(lane, s, v * self.rng.uniform(1 - spread, 1 + spread), truck=self.rng.random() < truck_ratio)
            s += spacing * self.rng.uniform(1 - jitter, 1 + jitter)


def exit_weave(seed: int = 3) -> Scenario:
    lanes = [main_lane(i) for i in range(4)]
    lanes.append(
        Lane(
            id=10,
            offset=[(0.0, -0.5 * W), (700.0, -0.5 * W), (830.0, -26.0)],
            s_start=560.0,
            s_end=900.0,
            taper_in=50.0,
            kind="exit",
        )
    )
    road = Road(
        [(150, 0.0), (80, 1 / 900), (250, 1 / 900), (80, 0.0), (200, 0.0), (80, -1 / 1200), (300, -1 / 1200)],
        lanes,
        33.0,
    )
    t = TrafficBuilder(seed)
    speeds = [20.0, 22.5, 25.0, 27.0]
    for lane, v in enumerate(speeds):
        clear = [(300.0, 22.0)] if lane == 3 else [(300.0, 7.0)]
        t.stream(lane, 0.0, 1150.0, v, spacing=34.0, keep_clear=clear, truck_ratio=0.12 if lane == 0 else 0.0)
    return Scenario(
        name="exit_weave",
        title="Weave across four lanes to the exit",
        subtitle="Dense traffic, 300 m to cross four lanes and catch the exit",
        road=road,
        route=Route(cruise_speed=27.0, target_lane=10),
        ego_lane=3,
        ego_s=300.0,
        ego_v=26.0,
        cars=t.cars,
        inflow={lane: (v, 34.0) for lane, v in enumerate(speeds)},
        make_car=t.spawner(0.08),
        finish_s=800.0,
        finish_lane=10,
        duration=45.0,
        highlight=(2.0, 15.0),
        seed=seed,
    )


def ramp_merge(seed: int = 7) -> Scenario:
    lanes = [main_lane(i) for i in range(3)]
    lanes.append(
        Lane(
            id=10,
            offset=[(0.0, -32.0), (230.0, -0.5 * W)],
            s_start=0.0,
            s_end=340.0,
            taper_out=60.0,
            taper_side=1,
            dead_end=True,
            kind="ramp",
        )
    )
    road = Road([(260, 0.0), (90, 1 / 700), (200, 1 / 700), (90, 0.0), (400, 0.0)], lanes, 30.0)
    t = TrafficBuilder(seed)
    for lane, v, spacing in ((0, 19.0, 26.0), (1, 22.5, 32.0), (2, 25.5, 38.0)):
        t.stream(lane, 0.0, 1050.0, v, spacing=spacing, truck_ratio=0.15 if lane == 0 else 0.0)
    t.car(10, 70.0, 16.0, v0=19.0)
    return Scenario(
        name="ramp_merge",
        title="Merge from a short on-ramp",
        subtitle="Zipper into a packed right lane before the ramp runs out",
        road=road,
        route=Route(cruise_speed=26.0),
        ego_lane=10,
        ego_s=20.0,
        ego_v=15.0,
        cars=t.cars,
        inflow={0: (19.0, 26.0), 1: (22.5, 32.0), 2: (25.5, 38.0)},
        make_car=t.spawner(0.1),
        finish_s=650.0,
        duration=45.0,
        highlight=(3.0, 15.0),
        seed=seed,
    )


def lane_closure(seed: int = 11) -> Scenario:
    lanes = [main_lane(0), main_lane(1), main_lane(2, s_end=640.0, taper_out=90.0, taper_side=-1, dead_end=True)]
    road = Road([(200, 0.0), (80, -1 / 800), (220, -1 / 800), (80, 0.0), (500, 0.0)], lanes, 30.0)
    t = TrafficBuilder(seed)
    truck_s = 360.0
    t.car(1, truck_s, 0.0, truck=True, stopped=True)
    t.car(1, truck_s - 16.0, 0.0, stopped=True)
    t.stream(0, 0.0, 1050.0, 22.0, spacing=38.0, keep_clear=[(60.0, 8.0)], truck_ratio=0.15)
    t.stream(1, 120.0, truck_s - 80.0, 21.0, spacing=45.0, keep_clear=[(60.0, 25.0)])
    t.stream(1, truck_s + 40.0, 1050.0, 23.0, spacing=45.0)
    t.stream(2, 0.0, 600.0, 24.0, spacing=40.0, keep_clear=[(60.0, 8.0)])
    return Scenario(
        name="lane_closure",
        title="Broken-down truck and a lane drop",
        subtitle="Centre lane blocked, left lane ends: everyone squeezes into one lane",
        road=road,
        route=Route(cruise_speed=25.0),
        ego_lane=1,
        ego_s=60.0,
        ego_v=22.0,
        cars=t.cars,
        inflow={0: (22.0, 38.0), 2: (24.0, 40.0)},
        make_car=t.spawner(0.1),
        finish_s=760.0,
        duration=50.0,
        highlight=(6.0, 15.0),
        seed=seed,
        planner=PlannerConfig(iterations=350),
    )


def curvy_overtake(seed: int = 5) -> Scenario:
    lanes = [main_lane(i) for i in range(3)]
    profile = [
        (120, 0.0),
        (90, 1 / 210),
        (150, 1 / 210),
        (150, -1 / 190),
        (140, -1 / 190),
        (150, 1 / 220),
        (160, 1 / 220),
        (110, 0.0),
        (90, -1 / 200),
        (160, -1 / 200),
        (120, 0.0),
        (300, 0.0),
    ]
    road = Road(profile, lanes, 36.0)
    t = TrafficBuilder(seed)
    blocking = [(0, 1), (1, 2), (0, 2), (0, 1), (1, 2), (0, 2), (0, 1), (1, 2), (0, 2), (0, 1)]
    for k, pair in enumerate(blocking):
        s, v = 130.0 + 110.0 * k, 17.5 + 0.3 * k
        for lane in pair:
            truck = lane == 0 and t.rng.random() < 0.6
            t.car(lane, s + t.rng.uniform(-8.0, 8.0), v, v0=v, truck=truck, threshold=4.0)
    return Scenario(
        name="curvy_overtake",
        title="Curvy three-lane highway at 110 km/h",
        subtitle="S-bends down to 190 m radius, slaloming through rolling roadblocks",
        road=road,
        route=Route(cruise_speed=30.5),
        ego_lane=1,
        ego_s=40.0,
        ego_v=27.0,
        cars=t.cars,
        finish_s=1350.0,
        duration=60.0,
        highlight=(7.0, 15.0),
        seed=seed,
    )


def overtake_exit(
    seed: int = 27,
    spacing: float = 45.0,
    weavers: int = 10,
    courtesy: float = 0.0,
    exit_from: float = 580.0,
) -> Scenario:
    lanes = [main_lane(i) for i in range(3)]
    lanes.append(
        Lane(
            id=10,
            offset=[(0.0, -0.5 * W), (880.0, -0.5 * W), (1010.0, -26.0)],
            s_start=700.0,
            s_end=1080.0,
            taper_in=50.0,
            kind="exit",
        )
    )
    profile = [(100, 0.0), (80, 1 / 450), (160, 1 / 450), (140, -1 / 500), (160, -1 / 500), (80, 0.0), (500, 0.0)]
    road = Road(profile, lanes, 40.0)
    t = TrafficBuilder(seed, courtesy=courtesy)
    rng = t.rng
    # slow trucks and cars keep right, mid-speed cars form rolling blocks, fast cars weave through everything
    slow = dict(threshold=4.0, politeness=0.0)
    mid = dict(threshold=0.3, politeness=0.05)
    fast = dict(threshold=0.1, politeness=0.0, T=0.8, a_max=2.6, b_safe=4.5)

    def slow_car(lane, s, v, register=True):
        return t.car(lane, s, v, v0=v, truck=rng.random() < 0.55, register=register, **slow)

    def mid_car(lane, s, v, register=True):
        return t.car(lane, s, v, v0=v, register=register, **mid)

    def fast_car(lane, s, v, register=True):
        return t.car(lane, s, v, v0=v + 2.0, register=register, **fast)

    lane_speed = {0: (17.0, 21.0), 1: (21.0, 25.0), 2: (23.0, 27.0)}
    blocks = [(0, 1), (1, 2), (0, 2), (1,), (2,), (0, 1), (1, 2)]
    s = 120.0
    while s < 880.0:
        for lane in blocks[int(rng.integers(len(blocks)))]:
            pos, v = s + rng.uniform(-6.0, 6.0), rng.uniform(*lane_speed[lane])
            if t.free(lane, pos):
                (slow_car if lane == 0 else mid_car)(lane, pos, v)
        s += spacing * rng.uniform(0.8, 1.2)
    for pos in np.linspace(200.0, 820.0, weavers):
        lane, pos = int(rng.integers(1, 3)), pos + rng.uniform(-10.0, 10.0)
        if not t.free(lane, pos, 25.0):
            lane = 3 - lane
        if t.free(lane, pos, 25.0):
            fast_car(lane, pos, rng.uniform(30.0, 34.0))
    for pos in np.arange(100.0, 1300.0, 45.0):
        pos += rng.uniform(-8.0, 8.0)
        if t.free(0, pos, 22.0):
            slow_car(0, pos, rng.uniform(*lane_speed[0]))

    def spawn(lane, s, v):
        if lane == 0:
            return slow_car(lane, s, v, register=False)
        if rng.random() < (0.3 if lane == 1 else 0.6):
            return fast_car(lane, s, rng.uniform(33.0, 38.0), register=False)
        return mid_car(lane, s, rng.uniform(*lane_speed[lane]), register=False)

    flows = {0: (19.0, 45.0), 1: (24.0, 60.0), 2: (30.0, 70.0)}
    return Scenario(
        name="overtake_exit",
        title="Sporty: weave through traffic, then take the exit",
        subtitle="Set speed 130 km/h, short headway, no courtesy from mixed-speed traffic",
        road=road,
        route=Route(cruise_speed=36.0, target_lane=10, target_from=exit_from),
        ego_lane=1,
        ego_s=60.0,
        ego_v=30.0,
        cars=t.cars,
        inflow=flows,
        make_car=spawn,
        finish_s=790.0,
        finish_lane=10,
        duration=40.0,
        seed=seed,
        style=SPORTY,
        highlight=(4.5, 40.0),
    )


SCENARIOS = {f.__name__: f for f in (overtake_exit, exit_weave, ramp_merge, lane_closure, curvy_overtake)}
