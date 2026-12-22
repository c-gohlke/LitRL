from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, List, cast

if TYPE_CHECKING:
    from lightning.pytorch import Trainer
from lightning.pytorch.callbacks import Callback
from lightning.pytorch.callbacks.model_summary import ModelSummary
from lightning.pytorch.loggers import MLFlowLogger

from litrl.common.huggingface import HuggingfaceCallback
from tests.fixtures.lightning.lightning import LightningFixtures


class TestHuggingfaceCallback(LightningFixtures):
    def test_logged_best_model(
        self,
        post_training_huggingface_callback: HuggingfaceCallback,
    ) -> None:
        assert isinstance(post_training_huggingface_callback.best_model_path, str)
        assert post_training_huggingface_callback.best_model_score == 1

    def test_run_id(
        self,
        huggingface_callback: HuggingfaceCallback,
        mlflow_trainer: Trainer,
    ) -> None:
        run_id = huggingface_callback.get_run_id(mlflow_trainer)
        assert isinstance(mlflow_trainer.logger, MLFlowLogger)
        assert run_id is not None
        assert run_id == mlflow_trainer.logger.run_id

    def test_upload_onnx(
        self,
        post_training_huggingface_callback: HuggingfaceCallback,
    ) -> None:
        post_training_huggingface_callback._update_onnx_model()
        assert len(post_training_huggingface_callback.model_operations) == 1
        commit = post_training_huggingface_callback.model_operations[0]
        local_onnx_path = Path(str(commit.path_or_fileobj))
        assert local_onnx_path.exists()
        assert local_onnx_path.suffix == ".onnx"
        hf_path = Path(commit.path_in_repo)
        assert hf_path.suffix == ".onnx"

    def test_update_config(
        self,
        post_training_huggingface_callback: HuggingfaceCallback,
    ) -> None:
        post_training_huggingface_callback._update_cfg()
        assert len(post_training_huggingface_callback.model_operations) == 1
        commit = post_training_huggingface_callback.model_operations[0]
        local_readme_path = Path(str(commit.path_or_fileobj))
        assert local_readme_path.exists()
        assert local_readme_path.suffix == ".yaml"
        hf_path = Path(commit.path_in_repo)
        assert hf_path.suffix == ".yaml"

    def test_update_readme(
        self,
        post_training_huggingface_callback: HuggingfaceCallback,
    ) -> None:
        post_training_huggingface_callback._update_readme()
        assert len(post_training_huggingface_callback.model_operations) == 1
        commit = post_training_huggingface_callback.model_operations[0]
        local_readme_path = Path(str(commit.path_or_fileobj))
        assert local_readme_path.exists()
        assert local_readme_path.suffix == ".md"
        hf_path = Path(commit.path_in_repo)
        assert hf_path.suffix == ".md"

    def test_update_model(
        self,
        post_training_huggingface_callback: HuggingfaceCallback,
    ) -> None:
        post_training_huggingface_callback._update_model()
        assert len(post_training_huggingface_callback.model_operations) == 1
        commit = post_training_huggingface_callback.model_operations[0]
        local_model_path = Path(str(commit.path_or_fileobj))
        assert local_model_path.exists()
        assert local_model_path == Path(
            post_training_huggingface_callback.best_model_path,
        )
        hf_path = Path(commit.path_in_repo)
        assert hf_path.suffix == ".pt"

    def test_update_dataset(
        self,
        post_training_huggingface_callback: HuggingfaceCallback,
    ) -> None:
        post_training_huggingface_callback._update_dataset()
        assert len(post_training_huggingface_callback.dataset_operations) == 1
        commit = post_training_huggingface_callback.dataset_operations[0]
        local_buffer_path = Path(str(commit.path_or_fileobj))
        assert local_buffer_path.exists()
        assert local_buffer_path.suffix == ".pt"
        hf_path = Path(commit.path_in_repo)
        assert hf_path.suffix == ".pt"

    def test_env_results(
        self,
        post_training_huggingface_callback: HuggingfaceCallback,
    ) -> None:
        post_training_huggingface_callback._update_env_results()
        assert len(post_training_huggingface_callback.model_operations) == 1
        commit = post_training_huggingface_callback.model_operations[0]
        assert isinstance(commit.path_or_fileobj, str)
        local_buffer_path = Path(str(commit.path_or_fileobj))
        assert local_buffer_path.exists()
        assert local_buffer_path.suffix == ".yaml"

    def test_model_results(
        self,
        post_training_huggingface_callback: HuggingfaceCallback,
    ) -> None:
        post_training_huggingface_callback._update_model_results()
        assert len(post_training_huggingface_callback.model_operations) == 1
        commit = post_training_huggingface_callback.model_operations[0]
        assert isinstance(commit.path_or_fileobj, str)
        local_buffer_path = Path(str(commit.path_or_fileobj))
        assert local_buffer_path.exists()
        assert local_buffer_path.suffix == ".yaml"

    def test_logs(
        self,
        mlflow_post_training_trainer: Trainer,
    ) -> None:
        callbacks = cast(List[Callback], mlflow_post_training_trainer.callbacks)  # type:ignore[attr-defined]
        assert len(callbacks) == 2
        hf_callback = None
        for callback in callbacks:
            if isinstance(callback, HuggingfaceCallback):
                hf_callback = callback
            else:
                assert isinstance(callback, ModelSummary)
        del hf_callback
        # don't call update_logs, it will upload to hf because GitCommitAdd operation doesn't accept folders
