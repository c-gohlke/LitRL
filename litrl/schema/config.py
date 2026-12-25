from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, Generic, Literal, Optional

from pydantic import ConfigDict, field_validator, model_validator
from pydantic.dataclasses import dataclass as pydantic_dataclass
from pydantic_settings import BaseSettings, PydanticBaseSettingsSource, SettingsConfigDict, YamlConfigSettingsSource

from litrl.common.mlflow import get_mlflow_run_id
from litrl.env.typing import EnvType
from litrl.model.base_module import LitRLModule
from litrl.schema.instantiator import InstantiatorClass
from litrl.schema.model import AnyModelConfigSchema, ModelConfigSchema
from litrl.schema.trainer import TrainerSchema  # noqa: TCH001

if TYPE_CHECKING:
    from typing_extensions import Self


@pydantic_dataclass(frozen=True, config=ConfigDict(extra="forbid"))
class ModelSchema(
    InstantiatorClass[LitRLModule[ModelConfigSchema[EnvType]]],
    Generic[EnvType],
):
    _target_: str
    cfg: AnyModelConfigSchema[EnvType]
    _recursive_: Literal[False] = False


class ConfigSchema(BaseSettings, Generic[EnvType]):
    model_config = SettingsConfigDict(extra="forbid")

    model: ModelSchema[EnvType]
    trainer: TrainerSchema
    tags: Dict[str, str]  # noqa: UP006
    load_path: Optional[str]  # noqa: UP007
    run_id: str

    @classmethod
    def settings_customise_sources(  # noqa: PLR0913
        cls: type[Self],
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        """Read the YAML files of `model_config`, then the keyword arguments on top of them."""
        del env_settings, dotenv_settings, file_secret_settings
        return init_settings, YamlConfigSettingsSource(settings_cls, deep_merge=True)

    @model_validator(mode="before")
    @classmethod
    def identify_run(cls: type[Self], data: dict[str, Any]) -> dict[str, Any]:
        """Give the run an MLflow id, tag it with what it trains, and pass both on to the logger."""
        run_id = data["run_id"] if "run_id" in data else get_mlflow_run_id()
        tags = {
            "model": data["model"]["_target_"],
            "env": data["model"]["cfg"]["env_id"],
            "run_id": run_id,
            **data.get("tags", {}),
        }
        logger = {**data["trainer"]["logger"], "tags": tags, "run_id": run_id}
        return {**data, "run_id": run_id, "tags": tags, "trainer": {**data["trainer"], "logger": logger}}

    @field_validator("load_path")
    @classmethod
    def ensure_exists(cls: type[Self], load_path: str | None = None) -> str | None:
        if not (load_path is None or load_path == "latest" or Path(load_path).exists()):
            msg: str = f"Path {load_path} does not exist"
            raise ValueError(msg)
        return load_path
