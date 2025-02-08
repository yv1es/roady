import pytest

from roady.scenarios import SCENARIOS
from roady.sim import Simulation


@pytest.mark.parametrize("name", list(SCENARIOS))
def test_scenario_succeeds(name):
    frames, outcome = Simulation(SCENARIOS[name]()).run()
    assert outcome.status == "success", outcome
    assert outcome.min_gap > 0.5
