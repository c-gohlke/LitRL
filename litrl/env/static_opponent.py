from __future__ import annotations

from typing import Any

from litrl.common.agent import Agent, RandomMultiAgent
from litrl.env.env import Env
from litrl.env.typing import ActType, MultiAgentEnv, ObsType


class StaticOpponentEnv(Env[ObsType, ActType]):
    """Play a two-player environment (e.g. Connect Four) as a single agent: `opponent` answers every move.

    The seat of the agent is drawn at each reset.
    """

    env: MultiAgentEnv[Any, Any, str]

    def __init__(
        self,
        env: MultiAgentEnv[Any, Any, str],
        opponent: Agent[Any, Any] | None,
        render_each_n_episodes: int | None,
    ) -> None:
        # Both seats have the same spaces.
        super().__init__(
            env,
            env.action_space("player_0"),
            env.observation_space("player_0")["observation"],
            render_each_n_episodes,
        )
        self.opponent: Agent[Any, Any] = opponent if opponent is not None else RandomMultiAgent()
        self._agent_started: bool

    @property
    def _opponent_name(self) -> str:
        return "player_1" if self._agent_started else "player_0"

    @property
    def _agent_name(self) -> str:
        return "player_0" if self._agent_started else "player_1"

    def _play(self, action: ActType) -> None:
        self.env.step(action)
        self.opponent.on_step(self.env, action)

    def _opponent_step(self) -> None:
        self._play(self.opponent.get_action(self.env))

    def _reset(self, seed: int | None, options: dict[str, Any]) -> tuple[ObsType, dict[str, Any]]:
        self.env.reset(seed=seed, options=options)
        self.opponent.on_reset(self.env)
        self._agent_started = bool(self.np_random.choice([True, False]))
        if not self._agent_started:
            self._opponent_step()
        observation = self.env.observe(self._agent_name)
        return observation["observation"], {"action_mask": observation["action_mask"]}

    def _step(self, action: ActType) -> tuple[ObsType, float, bool, bool, dict[str, Any]]:
        self._play(action)
        terminated = bool(self.env.terminations[self._agent_name])
        truncated = bool(self.env.truncations[self._agent_name])
        if not (terminated or truncated):
            self._opponent_step()
            terminated = terminated or bool(self.env.terminations[self._opponent_name])
            truncated = truncated or bool(self.env.truncations[self._opponent_name])
        info = self.env.infos[self.env.agent_selection]
        observation = self.env.observe(self._agent_name)
        info["action_mask"] = observation["action_mask"]
        return (
            observation["observation"],
            self.env._cumulative_rewards[self._agent_name],  # noqa: SLF001
            terminated,
            truncated,
            info,
        )
