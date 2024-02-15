from __future__ import annotations

from copy import deepcopy
from typing import TYPE_CHECKING, Any, Union

if TYPE_CHECKING:
    from typing_extensions import Self, TypeAlias

from litrl.algo.mcts.edge import Edge
from litrl.algo.mcts.node import Node
from litrl.env.typing import MultiAgentEnv

MctsActionType: TypeAlias = int
AnyNode: TypeAlias = Union[Node[Edge], Node[None]]


class MultiAgentMctsEnv(MultiAgentEnv[Any, Any, Any]):
    def copy(self) -> Self:
        return deepcopy(self)
