from __future__ import annotations

from abc import ABC
from enum import StrEnum
from typing import (
    TYPE_CHECKING,
    Any,
    Generic,
    Literal,
    Protocol,
    TypeVar,
    Union,
    runtime_checkable,
)

from typing_extensions import TypedDict

if TYPE_CHECKING:
    from gymnasium.spaces import Dict, Space
    from pettingzoo.utils import agent_selector
    from typing_extensions import Self


ConfigEnvId = Literal["cartpole", "lunar_lander", "breakout", "connect_four"]


# The env ids are `StrEnum`s: MLflow logs `str()` of a config value as the run's parameter, here the name itself.
class PettingZooId(StrEnum):
    """A two-player environment, by its name in configs, MLflow and the model repository."""

    CONNECT_FOUR = "ConnectFour-v3"


class GymId(StrEnum):
    """A single-player environment, by its name in configs, MLflow and the model repository."""

    CARTPOLE = "CartPole-v1"
    BREAKOUT = "BreakoutNoFrameskip-v4"
    LUNAR_LANDER = "LunarLander-v2"


EnvId = ConfigEnvId
ActType = TypeVar("ActType")
ObsType = TypeVar("ObsType")
MaskType = TypeVar("MaskType")
ObsType_co = TypeVar("ObsType_co", covariant=True)

ObsShape = TypeVar("ObsShape")
MaskShape = TypeVar("MaskShape")
AgentID = TypeVar("AgentID")


class MaskedObs(TypedDict, Generic[ObsType, MaskType]):
    observation: ObsType  # NDArray[ObsShape, Float64]
    action_mask: MaskType  # NDArray[Shape[MaskShape], Int64]


class MaskedInfo(TypedDict, Generic[MaskType]):
    action_mask: MaskType  # NDArray[MaskShape, Int64]


@runtime_checkable
class SingleAgentEnv(Protocol, Generic[ObsType_co, ActType]):
    """Gym environments interface.

    We use this class to facilitate typing consistency within the LitRL codebase.
    The API remains the same as in OpenAI Gym.
    """

    render_mode: str
    episode_steps: int

    @property
    def unwrapped(self) -> Self:
        ...

    @property
    def observation_space(self) -> Space[ObsType_co]:
        ...

    @property
    def action_space(self) -> Space[ActType]:
        ...

    def __init__(self, env_id: ConfigEnvId, **kwargs: Any) -> None:
        del env_id, kwargs
        ...

    def step(
        self,
        action: ActType,
    ) -> tuple[ObsType_co, float, bool, bool, dict[str, Any]]:
        ...

    def reset(
        self,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[ObsType_co, dict[str, Any]]:
        ...

    def close(self) -> None:
        ...

    def render(self) -> Any:
        ...


class MultiAgentEnv(ABC, Generic[ObsType_co, ActType, AgentID]):
    """PettingZoo environments are not very mature yet and yield unexpected bugs.

    LitRL environments follow the gym/pettingzoo API as closely as possible,
    but we ensure the environments are stable by converting them to a MultiAgentEnv class.
    """

    agent_selection: AgentID
    unwrapped: Self
    truncations: dict[str, int]
    terminations: dict[str, int]
    infos: dict[str, Any]
    _cumulative_rewards: dict[str, float]
    _agent_selector: agent_selector
    episode_steps: int  # TODO update properly
    render_mode: str | None
    metadata: dict[str, Any]

    def step(self, action: ActType) -> None:
        del action
        raise NotImplementedError

    def last(self) -> tuple[ObsType_co, float, bool, bool, dict[str, Any]]:
        raise NotImplementedError

    def observe(self, agent: AgentID) -> ObsType_co:
        del agent
        raise NotImplementedError

    def action_space(self, agent: AgentID) -> Space[ActType]:
        del agent
        raise NotImplementedError

    def observation_space(self, agent: AgentID) -> Dict:
        del agent
        raise NotImplementedError

    def reset(
        self,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> None:
        del seed, options
        raise NotImplementedError

    def close(self) -> None:
        raise NotImplementedError

    def render(self) -> None:
        raise NotImplementedError


EnvType = TypeVar(
    "EnvType",
    bound=Union[SingleAgentEnv[Any, Any], MultiAgentEnv[Any, Any, Any]],
)
