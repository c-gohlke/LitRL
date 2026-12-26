from __future__ import annotations

from copy import copy
from typing import TYPE_CHECKING, Any, List, Literal

if TYPE_CHECKING:
    from typing_extensions import Self, TypeAlias

import numpy as np
import numpy.typing as npt
from pettingzoo.classic.connect_four_v3 import raw_env as ConnectFourRaw

from litrl.env.typing import MaskedObs, MultiAgentEnv

if TYPE_CHECKING:
    from pettingzoo.utils import agent_selector

Board: TypeAlias = List[List[int]]
FlatBoard: TypeAlias = List[int]
ConnectFourActType: TypeAlias = int
ConnectFourObsShape: TypeAlias = npt.NDArray[np.int8]  # shape (7, 6)
ConnectFourMaskShape: TypeAlias = npt.NDArray[np.int8]  # shape (7,)
ConnectFourMaskedObs: TypeAlias = MaskedObs[ConnectFourObsShape, ConnectFourMaskShape]
ConnectFourAgentID: TypeAlias = Literal["player_0", "player_1"]


def flatten_board(board: Board) -> FlatBoard:
    return [item for row in board for item in row]


class ConnectFour(ConnectFourRaw, MultiAgentEnv[ConnectFourMaskedObs, ConnectFourActType, ConnectFourAgentID]):  # type: ignore[misc]
    """PettingZoo ConnectFour has multiple issues (reproducibility, typing) that we fix here."""

    def __init__(self, render_mode: str | None = None, screen_scaling: int = 9) -> None:
        super().__init__(render_mode=render_mode, screen_scaling=screen_scaling)
        self._agent_selector: agent_selector
        self.agent_selection: ConnectFourAgentID
        self.board: FlatBoard
        self.possible_agents: list[ConnectFourAgentID]
        self.episode_steps: int

    @property
    def unwrapped(self) -> Self:  # type: ignore[override]
        """Wrappers override this function to return the underlying raw environment."""
        return self

    def observe(self, agent: ConnectFourAgentID) -> MaskedObs[ConnectFourObsShape, ConnectFourMaskShape]:
        return super().observe(agent)

    def step(self, action: int) -> None:
        """Play a move; `episode_steps` only counts moves that were put on the board."""
        game_over = self.terminations[self.agent_selection] or self.truncations[self.agent_selection]
        super().step(action)  # raises on an illegal move
        if not game_over:
            self.episode_steps += 1

    def copy(self) -> ConnectFour:
        """Return an independent game at the same position; the spaces and the screen are shared."""
        new_env = object.__new__(type(self))
        new_env.__dict__.update(self.__dict__)
        new_env.board = self.board.copy()
        new_env.agents = self.agents.copy()
        new_env.rewards = self.rewards.copy()
        new_env._cumulative_rewards = self._cumulative_rewards.copy()  # noqa: SLF001
        new_env.terminations = self.terminations.copy()
        new_env.truncations = self.truncations.copy()
        new_env.infos = {agent: info.copy() for agent, info in self.infos.items()}
        new_env._agent_selector = copy(self._agent_selector)  # noqa: SLF001
        return new_env

    def reset(
        self,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> None:
        super().reset(seed=seed, options=options)
        self.episode_steps = 0
        if seed is not None:
            for agent_id in self.possible_agents:
                self.action_space(agent=agent_id).seed(seed=seed)
