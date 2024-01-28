from litrl.common.logger import LitRLLogger
from pathlib import Path
from lightning import Trainer
from tests.fixtures.lightning.boring import BoringModel
import pyrootutils
import uuid
import pytest

@pytest.fixture()
def path1():
    return str(Path().joinpath("mlruns"))

@pytest.fixture()
def path2():
    root = pyrootutils.find_root()
    local_path = root.joinpath("temp", "tests", str(uuid.uuid4()))  # type: ignore[no-any-return]
    return str(local_path)

@pytest.fixture()
def path3():
    root = pyrootutils.find_root()
    return root.joinpath("temp", "tests", str(uuid.uuid4())).as_uri()  # type: ignore[no-any-return]

@pytest.fixture
def dynamic_path(request):
    return request.getfixturevalue(request.param)

@pytest.mark.parametrize("dynamic_path", ["path1", "path2", "path3"], indirect=True)
def test_logger_different_path(dynamic_path: str)->None:
    logger=LitRLLogger(save_dir=dynamic_path),
    trainer = Trainer(
        logger=logger,
        max_epochs=2,
    )
    model = BoringModel()
    trainer.fit(model)
