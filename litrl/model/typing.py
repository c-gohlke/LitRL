from enum import Enum


class ModelId(Enum):
    """A model, by the name of its folder in the model repository."""

    ALPHAGO = "AlphaGo"
    SAC = "Sac"
    MASAC = "MaSac"


class ConfigModelId(Enum):
    """A model, by its `model.id` in a config."""

    SAC = "sac"
    MASAC = "masac"
    ALPHAGO = "alphago"
