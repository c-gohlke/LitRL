import uuid
from pathlib import Path

import pyrootutils
import pytest
from lightning import Trainer
from lightning.pytorch.demos.boring_classes import BoringModel

from litrl.common.logger import LitRLLogger


@pytest.fixture()
def relative_path() -> str:
    return str(Path().joinpath("mlruns"))


@pytest.fixture()
def absolute_path() -> str:
    root = pyrootutils.find_root()
    local_path = root.joinpath("temp", "tests", str(uuid.uuid4()))
    return str(local_path)


@pytest.fixture()
def uri_path() -> str:
    root = pyrootutils.find_root()
    return root.joinpath("temp", "tests", str(uuid.uuid4())).as_uri()  # type: ignore[no-any-return]


@pytest.mark.parametrize("path_fixture", ["relative_path", "absolute_path", "uri_path"])
def test_logger_different_path(path_fixture: str, request: pytest.FixtureRequest) -> None:
    path = request.getfixturevalue(path_fixture)
    logger = (LitRLLogger(save_dir=path),)
    trainer = Trainer(
        logger=logger,
        max_epochs=2,
    )
    model = BoringModel()
    trainer.fit(model)
