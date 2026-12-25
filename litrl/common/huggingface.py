from __future__ import annotations

import os
import uuid
import warnings
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.loggers import MLFlowLogger
from loguru import logger

from litrl.common.hub_upload import (
    DATASET_REPO_TYPE,
    DEFAULT_MODEL_REPO,
    MODEL_REPO_TYPE,
    RunUploader,
    TrainingRun,
)

if TYPE_CHECKING:
    import torch
    from lightning import Trainer

    from litrl.model.base_module import LitRLModule

__all__ = ["DATASET_REPO_TYPE", "DEFAULT_MODEL_REPO", "MODEL_REPO_TYPE", "HuggingfaceCallback"]


class DummyInputNotFoundWarning(Warning):
    pass


class ModelNotFoundWarning(Warning):
    pass


class NoBufferFoundWarning(Warning):
    pass


class HuggingfaceCallback(ModelCheckpoint):
    def __init__(  # noqa: PLR0913
        self,
        mode: Literal["min", "max"] = "max",
        monitor: Literal["val_reward"] = "val_reward",
        model_name: str = "actor",
        local_path: Path | None = None,
        *,
        upload_model: bool = True,
        upload_dataset: bool = True,
        upload_space: bool = True,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            mode=mode,
            monitor=monitor,
            dirpath=local_path,
            filename="{val_reward:.2f}__{epoch}__{step}",
            **kwargs,
        )
        self.model_name = model_name
        self.upload_model = upload_model and self._repo_is_configured("HF_MODEL_REPO")
        self.upload_dataset = upload_dataset and self._repo_is_configured("HF_DATASET_REPO")
        self.upload_space = upload_space
        self.local_path = local_path
        self.uploader: RunUploader

    @staticmethod
    def _repo_is_configured(env_var: str) -> bool:
        """Tell whether the repository to upload to is known, so training can go on without uploads if not."""
        if os.environ.get(env_var):
            return True
        logger.warning(f"{env_var} is not set, skipping the upload to that huggingface repository")
        return False

    def get_run_id(self, trainer: Trainer) -> str:
        if isinstance(trainer.logger, MLFlowLogger):
            if trainer.logger.run_id is None:
                msg = "MLFlowLogger has no run_id"
                raise ValueError(msg)
            return trainer.logger.run_id
        return str(uuid.uuid4())

    def on_fit_start(self, trainer: Trainer, pl_module: LitRLModule[Any]) -> None:  # type: ignore[override]
        if trainer.logger is None or trainer.logger.save_dir is None:
            msg = "trainer.logger.save_dir is None"
            raise ValueError(msg)
        super().on_fit_start(trainer=trainer, pl_module=pl_module)
        run_id = self.get_run_id(trainer)
        tempdir = Path.cwd().joinpath("temp", "huggingface", run_id) if self.local_path is None else self.local_path
        tempdir.mkdir(parents=True, exist_ok=True)
        mp4_dir: Path | None
        try:
            mp4_dir = Path(pl_module.val_env.video_folder)  # type: ignore[union-attr,arg-type]
        except AttributeError:
            mp4_dir = None

        model: torch.nn.Module | None
        try:
            model = getattr(pl_module, self.model_name)
        except AttributeError:
            warnings.warn(ModelNotFoundWarning(), stacklevel=1)
            model = None
        dummy_input: torch.Tensor | None
        try:
            dummy_input = pl_module.obs
        except AttributeError:
            warnings.warn(DummyInputNotFoundWarning(), stacklevel=1)
            dummy_input = None
        try:
            buffer = pl_module.buffer
        except AttributeError:
            warnings.warn(NoBufferFoundWarning(), stacklevel=1)
            buffer = None

        self.uploader = RunUploader(
            TrainingRun(
                cfg=pl_module.cfg,
                run_id=run_id,
                model_identifier=pl_module.__class__.__name__,
                log_dir=Path(trainer.logger.save_dir),
                tempdir=tempdir,
                mp4_dir=mp4_dir,
                model=model,
                dummy_input=dummy_input,
                buffer=buffer,
            ),
            upload_model=self.upload_model,
            upload_dataset=self.upload_dataset,
        )

    def _save_checkpoint(self, trainer: Trainer, filepath: str) -> None:
        """Save the ONNX model next to each checkpoint, so both hold the same weights."""
        super()._save_checkpoint(trainer, filepath)
        self.uploader.export_onnx_model(Path(filepath).with_suffix(".onnx"))

    def _remove_checkpoint(self, trainer: Trainer, filepath: str) -> None:
        super()._remove_checkpoint(trainer, filepath)
        Path(filepath).with_suffix(".onnx").unlink(missing_ok=True)

    def on_exception(  # type: ignore[override]
        self,
        trainer: Trainer,
        pl_module: LitRLModule[Any],
        exception: BaseException,
    ) -> None:
        if self.best_model_score is None:
            logger.debug(f"No model to upload: {self.best_model_score}")
            return None
        self.uploader.upload(self.best_model_path, float(self.best_model_score))
        return super().on_exception(trainer, pl_module, exception)

    def on_fit_end(self, trainer: Trainer, pl_module: LitRLModule[Any]) -> None:  # type: ignore[override]
        if self.best_model_score is None:
            logger.debug(f"No model to upload: {self.best_model_score}")
            return

        self.uploader.upload(self.best_model_path, float(self.best_model_score))
        super().on_fit_end(trainer, pl_module)
