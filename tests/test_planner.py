import numpy as np

from roady.prediction import Forecast, SeenVehicle
from roady.rrt_star import PlannerConfig, RRTStar, SpeedProfile, lane_pose
from roady.scenarios import lane_closure
from roady.vehicle import VehicleParams


def plan(vehicles, seed=0):
    road = lane_closure().road
    planner = RRTStar(road, VehicleParams(), PlannerConfig(iterations=300), seed=seed)
    start = lane_pose(road.lanes[1], 100.0)
    result = planner.plan(start, SpeedProfile(20.0, 20.0), 0, [1, 0], Forecast(road, vehicles))
    return road, result


def test_lane_change_on_empty_road():
    road, result = plan([])
    assert result.success
    s, d = road.frenet(result.maneuver[-1:, :2])
    assert abs(d[0] - road.lanes[0].center(s[0])) < 0.3
    assert result.goals > 0 and len(result.edges) == result.nodes - 1


def test_lane_change_stays_clear_of_traffic():
    road = lane_closure().road
    x, y, psi = lane_pose(road.lanes[0], 130.0)
    blocker = SeenVehicle(0, x, y, psi, 20.0, 4.6, 1.9)
    road, result = plan([blocker])
    assert result.success
    t = np.arange(len(result.path)) / 20.0
    xb = x + 20.0 * t * np.cos(psi)
    lateral = np.abs(result.path[:, 1] - y)
    longitudinal = np.abs(result.path[:, 0] - xb)
    assert not np.any((lateral < 1.9) & (longitudinal < 4.6))


def test_blocked_target_lane_has_no_plan():
    road = lane_closure().road
    wall = []
    for k, s in enumerate(np.arange(90.0, 260.0, 7.0)):
        x, y, psi = lane_pose(road.lanes[0], s)
        wall.append(SeenVehicle(k, x, y, psi, 20.0, 4.6, 1.9))
    _, result = plan(wall)
    assert not result.success
