"""Play a unit commitment day with the MILP agent and log it to MLflow."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import TYPE_CHECKING

import mlflow
from loguru import logger

from litrl.algo.unit_commitment.agent import MILPAgent
from litrl.algo.unit_commitment.figure import network_figure
from litrl.algo.unit_commitment.interface import UnitCommitmentInput
from litrl.algo.unit_commitment.unit_commitment import UnitCommitmentMILP
from litrl.env.typing import GymId
from litrl.env.unit_commitment import COST_COMPONENTS, UnitCommitment

if TYPE_CHECKING:
    import plotly.graph_objects as go

DAY_ARTIFACT = "unit_commitment/day.json"
NETWORK_ARTIFACT = "unit_commitment/network.json"


def play_day(seed: int) -> tuple[UnitCommitment, list[go.Figure]]:
    """Play the day, and draw the network in each hour of the plan the MILP makes for it before the first hour."""
    env = UnitCommitment.from_config()
    env.reset(seed=seed)
    unit_commitment_input = UnitCommitmentInput.from_env(env)
    plan = UnitCommitmentMILP.optimize(unit_commitment_input)
    network = [network_figure(unit_commitment_input, plan, hour) for hour in range(unit_commitment_input.horizon)]
    agent = MILPAgent()
    terminated = False
    while not terminated:
        _, _, terminated, _, _ = env.step(agent.get_action(env))
    return env, network


def log_day(env: UnitCommitment, network: list[go.Figure], seed: int, save_dir: Path) -> str:
    """Log the played day as a run of the MLflow store at `save_dir`, and return the id of the run."""
    mlflow.set_tracking_uri(str(save_dir))
    mlflow.set_experiment("Default")  # the experiment of the training runs, created in a store that has none
    with mlflow.start_run(tags={"env": GymId.UNIT_COMMITMENT.value, "agent": str(MILPAgent())}) as run:
        mlflow.log_param("seed", seed)
        mlflow.log_metric("cost/Total", env.costs.sum())
        for component, name in enumerate(COST_COMPONENTS):
            mlflow.log_metric(f"cost/{name}", env.costs[:, component].sum())
        mlflow.log_dict(
            {
                "generators": env.generators,
                "cost_components": COST_COMPONENTS,
                "demand": env.demand[: len(env.outputs)].tolist(),  # MW, (hours, buses)
                "outputs": env.outputs.tolist(),  # MW, (hours, generators)
                "costs": env.costs.tolist(),  # $, (hours, cost components)
            },
            DAY_ARTIFACT,
        )
        # One plotly figure per hour.
        mlflow.log_dict({"hours": [json.loads(figure.to_json()) for figure in network]}, NETWORK_ARTIFACT)
    run_id: str = run.info.run_id
    return run_id


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", required=True, type=int, help="the seed that picks the day among the env's scenarios")
    parser.add_argument("--save-dir", required=True, type=Path, help="the MLflow store of the runs, e.g. ~/mlflow")
    args = parser.parse_args()

    played_env, network_figures = play_day(args.seed)
    run_id = log_day(played_env, network_figures, args.seed, args.save_dir.expanduser())
    logger.info(f"Logged the day as run {run_id}")
