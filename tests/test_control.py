import numpy as np

from roady.cruise_control import AdaptiveCruiseControl
from roady.prediction import Forecast, SeenVehicle
from roady.scenarios import lane_closure
from roady.stanley import StanleyController
from roady.vehicle import BicycleState, Command, VehicleParams, step_bicycle


def test_stanley_converges_to_lane():
    road = lane_closure().road
    params = VehicleParams()
    path = road.lanes[0].path[:, :3]
    ctrl = StanleyController(params)
    ctrl.set_path(path)
    state = BicycleState(path[40, 0], path[40, 1] + 1.5, path[40, 2] + 0.05, 20.0)
    for _ in range(300):
        ddelta, debug = ctrl.command(state, 1 / 30)
        state = step_bicycle(state, Command(0.0, ddelta), params, 1 / 30)
    assert abs(debug.cross_track) < 0.1


def test_acc_stops_behind_stopped_vehicle():
    road = lane_closure().road
    params = VehicleParams()
    path = road.lanes[0].path[:, :3]
    ctrl = StanleyController(params)
    ctrl.set_path(path)
    acc = AdaptiveCruiseControl(params)
    x, y, psi = road.lanes[0].path[150, :3]
    obstacle = [SeenVehicle(0, x, y, psi, 0.0, 12.0, 2.5)]
    state = BicycleState(*path[20], 22.0)
    for _ in range(30 * 20):
        ddelta, debug = ctrl.command(state, 1 / 30)
        a, _ = acc.command(state, road, path, debug.index, Forecast(road, obstacle), 25.0)
        state = step_bicycle(state, Command(a, ddelta), params, 1 / 30)
    gap = np.hypot(state.x - x, state.y - y) - (12.0 + params.length) / 2
    assert state.v < 0.3
    assert 2.0 < gap < 12.0
