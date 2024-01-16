import warnings

from pydantic.warnings import PydanticDeprecatedSince20

from fixtures.algo.mcts_fixtures import MCTSFixtures
from fixtures.algo.node import NodeFixtures
from fixtures.env.board import BoardFixtures
from fixtures.env.connect_four import ConnectFourFixtures
from fixtures.lightning.boring import BoringValRewardLoggingActor
from fixtures.lightning.lightning import LightningFixtures

warnings.filterwarnings("ignore", category=PydanticDeprecatedSince20, module="mlflow")
warnings.filterwarnings(
    "ignore",
    category=PydanticDeprecatedSince20,
    module="huggingface_hub",
)

__all__ = [
    "MCTSFixtures",
    "ConnectFourFixtures",
    "NodeFixtures",
    "BoardFixtures",
    "BoringValRewardLoggingActor",
    "LightningFixtures",
]
