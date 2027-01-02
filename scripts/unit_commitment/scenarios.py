"""Draw days of demand for the unit commitment env and write those that can be served to a parquet file."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt
import pyarrow as pa
import pyarrow.parquet as pq
from loguru import logger

from litrl.algo.unit_commitment.interface import UnitCommitmentInput
from litrl.algo.unit_commitment.unit_commitment import UnitCommitmentMILP
from litrl.common.config import CONFIG_DIR, get_unit_commitment_config
from litrl.env.unit_commitment import FLOW_TOLERANCE, HORIZON, UnitCommitment

if TYPE_CHECKING:
    from collections.abc import Sequence

    from litrl.schema.unit_commitment import GeneratorSchema, UnitCommitmentEnvSchema

# $/MWh. At this price a plan has an imbalance only when no schedule of the generators avoids it.
UNAVOIDABLE_IMBALANCE_COST = 1e6


def draw_demand(rng: np.random.Generator, generators: Sequence[GeneratorSchema]) -> npt.NDArray[np.float64]:
    """Draw the demand of a day in MW, (hours, buses), with one more hour than the horizon."""
    hours = np.arange(HORIZON + 1)
    max_output = np.array([generator.max_output for generator in generators])
    # The share of what the generators can produce together that is demanded in each hour.
    daily_shape = (350 - 130 * np.cos(2 * np.pi * (hours - 4) / 24)) / 600
    total_demand = daily_shape * rng.uniform(0.9, 1.15) * max_output.sum()
    # Each generator sits at its own bus, which demands no more than the generator can produce.
    demand: npt.NDArray[np.float64] = total_demand[:, np.newaxis] * max_output / max_output.sum()
    return demand


def is_servable(demand: npt.NDArray[np.float64], config: UnitCommitmentEnvSchema) -> bool:
    """Tell whether the generators can serve the `demand` of a day in every hour and at every bus, without imbalance."""
    env = UnitCommitment(config, demand[np.newaxis])
    env.reset()
    plan = UnitCommitmentMILP.optimize(
        replace(UnitCommitmentInput.from_env(env), imbalance_cost=UNAVOIDABLE_IMBALANCE_COST),
    )
    return bool((np.abs(plan.imbalance) < FLOW_TOLERANCE).all())


def write_scenarios(scenarios: npt.NDArray[np.float64], path: Path) -> None:
    """Write the demand of each scenario, (scenarios, hours, buses) in MW, with one row per entry."""
    scenario, hour, bus = np.indices(scenarios.shape)
    table = pa.table(
        {"scenario": scenario.ravel(), "hour": hour.ravel(), "bus": bus.ravel(), "demand": scenarios.ravel()},
    )
    pq.write_table(table, path)


if __name__ == "__main__":
    config = get_unit_commitment_config()
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenarios", required=True, type=int, help="the number of days to write")
    parser.add_argument("--seed", required=True, type=int, help="the seed of the demand")
    parser.add_argument("--path", type=Path, default=CONFIG_DIR.joinpath("env", config.scenarios))
    args = parser.parse_args()

    generator = np.random.default_rng(args.seed)
    servable: list[npt.NDArray[np.float64]] = []
    drawn = 0
    while len(servable) < args.scenarios:
        day = draw_demand(generator, config.generators)
        drawn += 1
        if is_servable(day, config):
            servable.append(day)
    write_scenarios(np.stack(servable), args.path)
    logger.info(
        f"Wrote {len(servable)} scenarios to {args.path}; {drawn - len(servable)} of {drawn} drawn were rejected",
    )
