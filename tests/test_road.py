import numpy as np

from roady.scenarios import exit_weave, lane_closure, ramp_merge


def test_frenet_round_trip():
    road = exit_weave().road
    s = np.linspace(5, road.length - 5, 200)
    d = np.random.default_rng(1).uniform(-5, 14, 200)
    xy, _ = road.world(s, d)
    s2, d2 = road.frenet(xy)
    assert np.allclose(s, s2, atol=0.05)
    assert np.allclose(d, d2, atol=0.05)


def test_ramp_joins_main_road():
    road = ramp_merge().road
    assert road.neighbor(10, 100.0, 1) is None
    assert road.neighbor(10, 260.0, 1).id == 0
    assert road.lanes[10].dead_end


def test_lane_drop_narrows_to_zero():
    road = lane_closure().road
    lane = road.lanes[2]
    assert np.isclose(lane.width(0.0), lane.width_nominal)
    assert lane.width(lane.s_end - 1.0) < 0.1
    assert [l.id for l in road.lanes_at(lane.s_end + 5)] == [0, 1]
