from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest

from litrl.common.config import get_unit_commitment_config
from litrl.env.unit_commitment import HORIZON, read_scenarios
from litrl.schema.unit_commitment import UnitCommitmentEnvSchema
from scripts.unit_commitment.scenarios import draw_demand, is_servable, write_scenarios

CONFIG = get_unit_commitment_config()


def test_drawn_day_is_servable() -> None:
    demand = draw_demand(np.random.default_rng(0), CONFIG.generators)
    assert demand.shape == (HORIZON + 1, CONFIG.n_buses)
    assert is_servable(demand, CONFIG)


def test_day_that_demands_more_than_the_lines_bring_is_not_servable() -> None:
    demand = draw_demand(np.random.default_rng(0), CONFIG.generators)
    lines_of_bus_0 = sum(line.capacity for line in CONFIG.lines if 0 in (line.sender, line.receiver))
    demand[12] = 0
    demand[12, 0] = CONFIG.generators[0].max_output + lines_of_bus_0 + 1
    assert not is_servable(demand, CONFIG)


def test_day_below_the_least_a_generator_produces_is_not_servable() -> None:
    demand = draw_demand(np.random.default_rng(0), CONFIG.generators)
    demand[12] = 0
    demand[12, 0] = min(generator.min_output for generator in CONFIG.generators) / 2
    assert not is_servable(demand, CONFIG)


def test_scenarios_are_read_as_they_were_written(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    scenarios = np.stack([draw_demand(rng, CONFIG.generators), draw_demand(rng, CONFIG.generators)])
    path = tmp_path.joinpath("scenarios.parquet")
    write_scenarios(scenarios, path)
    assert (read_scenarios(path, CONFIG.n_buses) == scenarios).all()


def test_config_needs_one_generator_per_bus() -> None:
    with pytest.raises(ValueError, match="one entry per bus"):
        UnitCommitmentEnvSchema(**{**asdict(CONFIG), "n_buses": CONFIG.n_buses + 1})
