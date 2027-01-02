from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt

from litrl.algo.unit_commitment.interface import UnitCommitmentInput
from litrl.algo.unit_commitment.unit_commitment import UnitCommitmentMILP
from litrl.common.agent import Agent
from litrl.env.unit_commitment import UnitCommitment

if TYPE_CHECKING:
    import gymnasium as gym

Action = npt.NDArray[np.float32]


class MILPAgent(Agent[Any, Action]):
    """Plays the first hour of the cheapest plan for the rest of the day, whose demand it reads from the env."""

    def get_action(self, env: gym.Env[Any, Action]) -> Action:
        unit_commitment = env.unwrapped
        if not isinstance(unit_commitment, UnitCommitment):
            raise NotImplementedError
        unit_commitment_input = UnitCommitmentInput.from_env(unit_commitment)
        results = UnitCommitmentMILP.optimize(unit_commitment_input)
        # The env reads any output above zero as a running generator and rejects one outside its range.
        output = np.clip(results.output[0], unit_commitment_input.min_output, unit_commitment_input.max_output)
        output = np.where(results.commitment[0], output, 0)
        flow = results.line_flow[0, unit_commitment.senders, unit_commitment.receivers]
        flow = np.clip(flow, -unit_commitment.line_capacity, unit_commitment.line_capacity)
        return np.concatenate([output, flow]).astype(np.float32)
