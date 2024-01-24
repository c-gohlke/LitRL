from __future__ import annotations

import uuid
from typing import TYPE_CHECKING, Generator

if TYPE_CHECKING:
    from pathlib import Path

import pyrootutils
import pytest
from lightning.pytorch import Trainer
from lightning.pytorch.loggers import CSVLogger

from litrl.common.huggingface import HuggingfaceCallback
from litrl.common.logger import LitRLLogger
from tests.fixtures.lightning.boring import BoringValRewardLoggingActor


class LightningFixtures:
    @pytest.fixture(scope="class")
    def local_path(self) -> Path:
        root = pyrootutils.find_root()
        return root.joinpath("temp", "tests", str(uuid.uuid4()))  # type: ignore[no-any-return]

    @pytest.fixture(scope="class")
    def huggingface_callback(self, local_path: Path) -> HuggingfaceCallback:
        return HuggingfaceCallback(
            mode="max",
            monitor="val_reward",
            filename="tests",
            model_name="layer",
            upload_dataset=False,
            upload_model=False,
            local_path=local_path,
        )

    @pytest.fixture(scope="class")
    def boring_model(self) -> BoringValRewardLoggingActor:
        return BoringValRewardLoggingActor()

    @pytest.fixture(scope="class")
    def post_training(
        self,
        local_path: Path,
        max_epochs: int = 2,
    ) -> tuple[BoringValRewardLoggingActor, HuggingfaceCallback]:
        boring_model = BoringValRewardLoggingActor()
        callback = HuggingfaceCallback(
            mode="max",
            monitor="val_reward",
            filename="tests",
            model_name="layer",
            upload_dataset=False,
            upload_model=False,
            local_path=local_path,
        )
        trainer = Trainer(
            callbacks=[callback],
            logger=CSVLogger(local_path),
            max_epochs=max_epochs,
            enable_progress_bar=False,
        )
        trainer.fit(boring_model)
        return boring_model, callback

    @pytest.fixture(scope="class")
    def mlflow_trainer(
        self,
        huggingface_callback: HuggingfaceCallback,
        local_path: Path,
        max_epochs: int = 2,
    ) -> Trainer:
        return Trainer(
            callbacks=[huggingface_callback],
            logger=LitRLLogger(save_dir=str(local_path.joinpath("mlruns"))),
            max_epochs=max_epochs,
            enable_progress_bar=False,
        )

    @pytest.fixture(scope="class")
    def mlflow_post_training_trainer(
        self,
        mlflow_trainer: Trainer,
    ) -> Trainer:
        boring_model = BoringValRewardLoggingActor()
        mlflow_trainer.fit(boring_model)
        return mlflow_trainer

    @pytest.fixture()
    def post_training_huggingface_callback(
        self,
        post_training: tuple[BoringValRewardLoggingActor, HuggingfaceCallback],
    ) -> Generator[HuggingfaceCallback, None, None]:
        callback = post_training[1]
        yield post_training[1]
        callback.model_operations = []
        callback.dataset_operations = []
