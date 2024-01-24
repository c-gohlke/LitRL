import pytest
from lightning.pytorch import Trainer
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger

from tests.fixtures.lightning.boring import BoringValRewardLoggingActor


class TestModelCheckpointCallback:
    @pytest.fixture()
    def model_callback(self) -> ModelCheckpoint:
        return ModelCheckpoint(mode="max", monitor="val_reward", filename="tests")

    def test_model_checkpoint(self, model_callback: ModelCheckpoint) -> None:
        model = BoringValRewardLoggingActor()
        max_epochs = 2
        trainer = Trainer(
            callbacks=[model_callback],
            logger=CSVLogger("temp/tests"),
            max_epochs=max_epochs,
            enable_progress_bar=False,
        )
        trainer.fit(model)
        assert isinstance(model_callback.best_model_path, str)
        assert model_callback.best_model_score == max_epochs - 1
