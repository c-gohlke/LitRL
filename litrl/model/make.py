from __future__ import annotations

from typing import TYPE_CHECKING, Any

from litrl.model.alphago.model import AlphaGo
from litrl.model.sac.masac import MaSac
from litrl.model.sac.model import Sac

if TYPE_CHECKING:
    from litrl.model.base_module import LitRLModule
    from litrl.model.typing import ConfigModelId
    from litrl.schema.config import ModelSchema

MODELS: dict[ConfigModelId, type[LitRLModule[Any]]] = {"sac": Sac, "masac": MaSac, "alphago": AlphaGo}


def make_model(cfg: ModelSchema[Any]) -> LitRLModule[Any]:
    return MODELS[cfg.id](cfg.cfg)
