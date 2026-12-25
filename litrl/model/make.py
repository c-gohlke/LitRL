from __future__ import annotations

from typing import TYPE_CHECKING, Any

from litrl.model.alphago.model import AlphaGo
from litrl.model.sac.masac import MaSac
from litrl.model.sac.model import Sac
from litrl.schema.model import AlphaGoConfigSchema, MultiagentConfigSchema, SacConfigSchema

if TYPE_CHECKING:
    from litrl.model.base_module import LitRLModule
    from litrl.schema.config import ModelSchema


def make_model(cfg: ModelSchema[Any]) -> LitRLModule[Any]:
    match cfg.id, cfg.cfg:
        case "sac", SacConfigSchema() as model_cfg:
            return Sac(model_cfg)
        case "masac", MultiagentConfigSchema() as model_cfg:
            return MaSac(model_cfg)
        case "alphago", AlphaGoConfigSchema() as model_cfg:
            return AlphaGo(model_cfg)
        case _:
            msg = f"Model {cfg.id} cannot be built from a {type(cfg.cfg).__name__}"
            raise TypeError(msg)
