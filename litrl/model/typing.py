from enum import Enum
from typing import Literal


class ModelId(Enum):
    """A model, by the name of its folder in the model repository."""

    ALPHAGO = "AlphaGo"
    SAC = "Sac"
    MASAC = "MaSac"


ConfigModelId = Literal["sac", "masac", "alphago"]
