import os
import warnings

# LitRL logs to a local MLflow file store; MLflow 3 refuses that backend unless explicitly allowed.
os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")

from pydantic.warnings import PydanticDeprecatedSince20  # noqa: E402

from litrl._version import __version__  # noqa: E402
from litrl.env.make import make, make_multiagent  # noqa: E402

warnings.filterwarnings("ignore", category=PydanticDeprecatedSince20, module="mlflow")
warnings.filterwarnings("ignore", category=UserWarning, module="pydantic")
warnings.filterwarnings(
    "ignore",
    category=PydanticDeprecatedSince20,
    module="huggingface_hub",
)

__all__ = ["make", "make_multiagent", "__version__"]
