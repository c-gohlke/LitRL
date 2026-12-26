from __future__ import annotations

from typing import TYPE_CHECKING, Any

from litrl.model.alphago.model import AlphaGo
from litrl.model.sac.masac import MaSac
from litrl.model.sac.model import Sac
from litrl.model.typing import ConfigModelId
from litrl.schema.model import AlphaGoConfigSchema, MultiagentConfigSchema, SacConfigSchema

if TYPE_CHECKING:
    from litrl.model.base_module import LitRLModule
    from litrl.schema.config import ConfigSchema


def make_model(cfg: ConfigSchema[Any]) -> LitRLModule[Any]:
    match cfg.model.id, cfg.model.cfg:
        case ConfigModelId.SAC, SacConfigSchema() as model_cfg:
            return Sac(model_cfg, cfg.env)
        case ConfigModelId.MASAC, MultiagentConfigSchema() as model_cfg:
            return MaSac(model_cfg, cfg.env)
        case ConfigModelId.ALPHAGO, AlphaGoConfigSchema() as model_cfg:
            return AlphaGo(model_cfg, cfg.env)
        case _:
            msg = f"Model {cfg.model.id.value} cannot be built from a {type(cfg.model.cfg).__name__}"
            raise TypeError(msg)
