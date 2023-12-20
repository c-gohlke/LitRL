from pathlib import Path
from pydantic import field_validator
from pydantic.dataclasses import is_pydantic_dataclass
from pydantic.dataclasses import dataclass as pydantic_dataclass
from typing import Literal
import hydra
from pydantic import RootModel, BaseModel
from lightning import LightningModule, Trainer
from gymnasium import Env
from loguru import logger
from typing import TypeVar, Generic, Any, Union
import inspect
import omegaconf
InstanceClass = TypeVar("InstanceClass")

def check_instantiatable(info_dict, key, key_type)->None:
    if key_type == InstantiatorClass or (inspect.isclass(key_type) and issubclass(key_type, InstantiatorClass)):
        try:
            schema = key_type(**info_dict[key])
        except TypeError as e:
            raise ValueError(info_dict, key, key_type) from e
        except KeyError as e:
            raise ValueError(info_dict, key, key_type) from e
        instance = schema.instantiate()
        info_dict[key] = instance
    # elif is_pydantic_dataclass(key_type):
    #     sub_info_dict = info_dict[key]
    #     info_dict[key] = key_type(**sub_info_dict)
    #     for sub_key, sub_key_type in key_type.__annotations__.items():
    #         check_instantiatable(sub_info_dict, sub_key, sub_key_type)

@pydantic_dataclass(frozen=True)
class InstantiatorClass(Generic[InstanceClass]):
    _target_: str
    
    def instantiate(self)->InstanceClass:
        pydantic_model = RootModel(self)
        info_dict = pydantic_model.model_dump()
        # for key, key_type in self.__annotations__.items():
        #     check_instantiatable(info_dict, key, key_type)
        return hydra.utils.instantiate(config=info_dict)

@pydantic_dataclass(frozen=True)
class MCTSConfigSchema:
    simulations: int

@pydantic_dataclass(frozen=True)
class AgentSchema(InstantiatorClass[Env]):
    pass

@pydantic_dataclass(frozen=True)
class MCTSAgentSchema(InstantiatorClass[Env]):
    cfg: MCTSConfigSchema | None

@pydantic_dataclass(frozen=True)
class EnvSchema(InstantiatorClass[Env]):
    id: str
    opponent: None | AgentSchema | MCTSAgentSchema= None
    val: bool | None = None

@pydantic_dataclass
class BufferSchema:
    batch_size: int
    max_size: int

@pydantic_dataclass(frozen=True)
class ModelConfigSchema:
    seed: int
    lr: float
    gamma: float
    warm_start_steps: int
    hidden_size: int
    n_hidden_layers: int
    buffer: BufferSchema
    epsilon: float
    target_entropy: float
    tau: float

    @field_validator("lr")
    def validate_lr(cls, lr: float) -> float:
        if lr < 0:
            raise ValueError(f"'lr' can't be less than 0, got: {lr}")
        return lr

@pydantic_dataclass(frozen=True)
class ModelSchema(InstantiatorClass[LightningModule]):
    _target_: str
    cfg: ModelConfigSchema
    env_fabric: EnvSchema
    val_env_fabric: EnvSchema
    _recursive_: Literal[False] = False

@pydantic_dataclass
class LoggerSchema:
    _target_: str
    log_model: bool
    tags: dict[str, str]

@pydantic_dataclass(frozen=True)
class TrainerSchema(InstantiatorClass[Trainer]):
    _target_: str
    log_every_n_steps: int
    limit_train_batches: int
    max_epochs: int
    logger: LoggerSchema
    callbacks: list

@pydantic_dataclass
class ConfigSchema:
    model: ModelSchema
    trainer: TrainerSchema
    tags: dict[str, str]
    load: None | str
    
    @field_validator("load")
    def load(cls, load: str) -> str | None:
        if load is None or load == "latest":
            return load
        elif Path(load).exists():
            return load
        else:
            raise ValueError(f"Path {load} does not exist")