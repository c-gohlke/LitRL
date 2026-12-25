from __future__ import annotations

import os
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import git
import torch
import yaml
from huggingface_hub import CommitOperationAdd, HfApi, metadata_eval_result
from huggingface_hub.errors import RepositoryNotFoundError
from huggingface_hub.repocard import metadata_save
from hydra.core.hydra_config import HydraConfig
from loguru import logger
from moviepy import VideoFileClip
from pydantic import RootModel

from litrl._version import __version__

if TYPE_CHECKING:
    from hydra.conf import HydraConf

    from litrl.schema.model import ModelConfigSchema

DEFAULT_MODEL_REPO = "c-gohlke/LitRL"
MODEL_REPO_TYPE = "model"
DATASET_REPO_TYPE = "dataset"


@dataclass
class TrainingRun:
    """What a training run leaves behind to upload."""

    cfg: ModelConfigSchema[Any]
    run_id: str
    model_identifier: str
    log_dir: Path
    tempdir: Path
    mp4_dir: Path | None
    model_name: str  # the attribute of the Lightning module that holds `model`
    model: torch.nn.Module | None
    dummy_input: torch.Tensor | None
    buffer: Any


class RunUploader:
    """Gathers the files of a training run and commits them to the Hugging Face model and dataset repositories."""

    def __init__(self, run: TrainingRun, *, upload_model: bool, upload_dataset: bool) -> None:
        self.run = run
        self.upload_model = upload_model
        self.upload_dataset = upload_dataset
        self.model_operations: list[CommitOperationAdd] = []
        self.dataset_operations: list[CommitOperationAdd] = []
        self.hf_api = HfApi(token=os.environ.get("HUGGINGFACE_TOKEN"))
        env_identifier = run.cfg.env_fabric.id
        self.hf_env_dir = f"models/{env_identifier}"
        self.hf_model_dir = f"{self.hf_env_dir}/{run.model_identifier}"
        self.hf_model_run_dir = f"{self.hf_model_dir}/{run.run_id}"
        self.hf_data_dir = f"datasets/{env_identifier}/{run.model_identifier}/{run.run_id}"

    def ensure_repo(self, repo_id: str, repo_type: str) -> None:
        """Create the repository if it does not exist yet."""
        try:
            self.hf_api.repo_info(repo_id, repo_type=repo_type)
        except RepositoryNotFoundError:
            self.hf_api.create_repo(repo_id, repo_type=repo_type)

    def upload(self, best_model_path: str, best_model_score: float) -> None:
        if self.upload_model:
            # The results files below are read from the repository, so it has to exist first.
            self.ensure_repo(os.environ["HF_MODEL_REPO"], MODEL_REPO_TYPE)
            self.add_env_results(best_model_score)
            self.add_model_results(best_model_score)
            self.add_onnx_model(best_model_path)
            self.add_checkpoint(best_model_path)
            self.add_readme()
            self.add_config()
            self.add_hydra_config()
            self.add_videos(best_model_path)
            self.add_logs()
            try:
                self.hf_api.create_commit(
                    repo_id=os.environ["HF_MODEL_REPO"],
                    repo_type=MODEL_REPO_TYPE,
                    operations=self.model_operations,
                    commit_message="Upload new model run",
                )
            except RuntimeError as e:
                logger.error(f"Can't upload model to huggingface! {e}")

        if self.upload_dataset:
            self.ensure_repo(os.environ["HF_DATASET_REPO"], DATASET_REPO_TYPE)
            self.add_dataset()
            try:
                self.hf_api.create_commit(
                    repo_id=os.environ["HF_DATASET_REPO"],
                    repo_type=DATASET_REPO_TYPE,
                    operations=self.dataset_operations,
                    commit_message="Upload dataset",
                )
            except RuntimeError as e:
                logger.error(f"Can't upload dataset to huggingface! {e}")

    def add_logs(self) -> None:
        if not self.run.log_dir.exists():
            logger.error(f"log dir not found {self.run.log_dir}")
            return

        hf_log_path = f"{self.hf_model_run_dir}/mlruns"
        experiment_id = 0  # TODO get from mlflow
        local_log_path = self.run.log_dir.joinpath(str(experiment_id), self.run.run_id)
        if not local_log_path.exists():
            logger.error(f"local log path not found {local_log_path}")
            return
        self.hf_api.upload_folder(
            repo_id=os.environ["HF_MODEL_REPO"],
            repo_type=MODEL_REPO_TYPE,
            path_in_repo=hf_log_path,
            folder_path=local_log_path,
            commit_message="Upload mlruns",
        )

    def _published_results(self, hf_results_path: str) -> dict[str, float]:
        """Read a results file of the model repository; a file that is not there yet has no results."""
        repo_id = os.environ["HF_MODEL_REPO"]
        if hf_results_path not in self.hf_api.list_repo_files(repo_id, repo_type=MODEL_REPO_TYPE):
            return {}
        local_path = self.hf_api.hf_hub_download(repo_id=repo_id, repo_type=MODEL_REPO_TYPE, filename=hf_results_path)
        with Path(local_path).open() as file:
            return yaml.safe_load(file)  # type: ignore[no-any-return]

    def _add_results(self, results: dict[str, float], hf_results_path: str, local_name: str) -> None:
        local_path = self.run.tempdir.joinpath(local_name)
        with local_path.open("w") as file:
            yaml.dump(results, file)
        self.model_operations.append(
            CommitOperationAdd(path_in_repo=hf_results_path, path_or_fileobj=str(local_path)),
        )

    def add_env_results(self, best_model_score: float) -> None:
        """Record the score as this model's best on the env, unless a published run of the model did better."""
        hf_env_results_path = f"{self.hf_env_dir}/results.yaml"
        results = self._published_results(hf_env_results_path)
        best_published = results.get(self.run.model_identifier)
        if best_published is not None and best_published > best_model_score:
            logger.info(f"Trained model score {best_model_score} is less than best found {best_published}")
            return
        results[self.run.model_identifier] = best_model_score
        self._add_results(results, hf_env_results_path, "env_results.yaml")

    def add_model_results(self, best_model_score: float) -> None:
        """Add the score of this run to the scores of the model's published runs."""
        hf_model_results_path = f"{self.hf_model_dir}/results.yaml"
        results = self._published_results(hf_model_results_path)
        results[self.run.run_id] = best_model_score
        self._add_results(results, hf_model_results_path, "model_results.yaml")

    def add_videos(self, best_model_path: str) -> None:
        if self.run.mp4_dir is None:
            logger.error("mp4_dir is None")
            return
        if not self.run.mp4_dir.exists():
            logger.error(f"mp4_dir not found {self.run.mp4_dir}")
            return
        if best_model_path == "":
            logger.error("Best model not found")
            return
        best_metrics = Path(best_model_path).stem.split("__")  # ['val_reward=-51.24', 'epoch=1', 'step=3000']
        logger.debug(best_metrics)
        best_epoch = best_metrics[1].strip("epoch=")

        for file in self.run.mp4_dir.iterdir():
            logger.debug(file)
            try:
                _, key, value = file.stem.split("-")
            except ValueError as e:
                msg = f"problem processing {file.stem}"
                raise ValueError(msg) from e
            if key != "epoch":
                logger.warning("unexpected format")
                continue
            if file.suffix != ".mp4":
                logger.warning("unexpected format")
                continue
            if value == best_epoch:
                hf_mp4_path = f"{self.hf_model_run_dir}/{file.stem}{file.suffix}"
                mp4_commit = CommitOperationAdd(
                    path_in_repo=hf_mp4_path,
                    path_or_fileobj=str(file),
                )
                self.model_operations.append(mp4_commit)
                self._add_gif(file)

    def _add_gif(self, demo_mp4_file: Path) -> None:
        video_clip = VideoFileClip(str(demo_mp4_file))
        demo_gif_file = demo_mp4_file.with_suffix(".gif")
        video_clip.write_gif(str(demo_gif_file))  # , fps=30)  # TODO check fps

        hf_gif_path = f"{self.hf_model_run_dir}/{demo_gif_file.stem}{demo_gif_file.suffix}"
        gif_commit = CommitOperationAdd(
            path_in_repo=hf_gif_path,
            path_or_fileobj=str(demo_gif_file),
        )
        self.model_operations.append(gif_commit)

    def add_onnx_model(self, best_model_path: str) -> None:
        onnx_path = self._export_onnx_model(best_model_path)
        if onnx_path is None:
            logger.error("onnx path is None")
            return
        hf_onnx_path = f"{self.hf_model_run_dir}/model.onnx"
        onnx_commit = CommitOperationAdd(
            path_in_repo=hf_onnx_path,
            path_or_fileobj=str(onnx_path),
        )
        self.model_operations.append(onnx_commit)

    def add_checkpoint(self, best_model_path: str) -> None:
        hf_checkpoint_path = f"{self.hf_model_run_dir}/model.pt"
        logger.info(f"best model path is {best_model_path}")
        if best_model_path == "":
            logger.error("Best model not found")
            return
        self.model_operations.append(
            CommitOperationAdd(
                path_in_repo=hf_checkpoint_path,
                path_or_fileobj=best_model_path,
            ),
        )

    def add_config(self) -> None:
        hf_config_path = f"{self.hf_model_run_dir}/model_config.yaml"
        temp_config_path = self.run.tempdir.joinpath("model_config.yaml")

        with temp_config_path.open(mode="w", encoding="utf-8") as file:
            # Plain data, so that reading it back needs no Python objects from the yaml loader.
            yaml.safe_dump(RootModel(self.run.cfg).model_dump(mode="json"), file)

        self.model_operations.append(
            CommitOperationAdd(
                path_in_repo=hf_config_path,
                path_or_fileobj=temp_config_path,
            ),
        )

    def add_hydra_config(self) -> None:
        instance = HydraConfig.instance()
        if instance.cfg is None:
            msg = "HydraConfig was not set"
            logger.warning(msg)
            return
        hydra_conf: HydraConf = instance.cfg.hydra  # type: ignore[attr-defined]
        if hydra_conf.output_subdir is None:
            return
        hydra_dir = Path(hydra_conf.output_subdir)
        hydra_config_path = hydra_dir.joinpath("config.yaml")
        if hydra_config_path.exists():
            hf_hydra_config_path = f"{self.hf_model_run_dir}/config.yaml"
            self.model_operations.append(
                CommitOperationAdd(
                    path_in_repo=hf_hydra_config_path,
                    path_or_fileobj=hydra_config_path,
                ),
            )

        hydra_overrides_path = hydra_dir.joinpath("overrides.yaml")
        if hydra_overrides_path.exists():
            hf_hydra_overrides_path = f"{self.hf_model_run_dir}/overrides.yaml"
            self.model_operations.append(
                CommitOperationAdd(
                    path_in_repo=hf_hydra_overrides_path,
                    path_or_fileobj=hydra_overrides_path,
                ),
            )

    def add_readme(self) -> None:
        hf_readme_path = f"{self.hf_model_run_dir}/README.md"
        temp_readme_path = self.run.tempdir.joinpath("README.md")

        self.write_readme_metadata(readme_path=temp_readme_path)
        self.model_operations.append(
            CommitOperationAdd(
                path_in_repo=hf_readme_path,
                path_or_fileobj=temp_readme_path,
            ),
        )

    def write_readme_metadata(self, readme_path: Path) -> None:
        metadata: dict[str, str | list[str] | dict[str, Any]] = metadata_eval_result(
            model_pretty_name="mock",
            task_pretty_name="reinforcement-learning",
            task_id="reinforcement-learning",
            metrics_pretty_name="mean_reward",
            metrics_id="mean_reward",
            metrics_value="mock +/- mock",
            dataset_pretty_name="mock",
            dataset_id="mock",
        )
        metadata["tags"] = [
            "reinforcement-learning",
            "connect-four",
            "pytorch",
            "custom-implementation",
            "generic",
        ]
        litrl_info = {"version": __version__}
        try:
            repo = git.Repo(search_parent_directories=True)
        except git.InvalidGitRepositoryError:
            logger.info("Not running from a git checkout, the model card will only carry the litrl version")
        else:
            litrl_info["repo_url"] = repo.remotes.origin.url
            litrl_info["commit_hash"] = repo.head.object.hexsha
        metadata["run_info"] = {"litrl": litrl_info}
        metadata_save(local_path=readme_path, data=metadata)

    def _export_onnx_model(self, best_model_path: str) -> Path | None:
        """Export the model with the weights of the best checkpoint, on the CPU."""
        if self.run.model is None or self.run.dummy_input is None or best_model_path == "":
            return None
        # The checkpoint is this run's own; it holds the pickled config next to the weights.
        checkpoint = torch.load(best_model_path, map_location="cpu", weights_only=False)  # nosec B614
        prefix = f"{self.run.model_name}."
        best_model = deepcopy(self.run.model).cpu()
        best_model.load_state_dict(
            {
                name.removeprefix(prefix): weights
                for name, weights in checkpoint["state_dict"].items()
                if name.startswith(prefix)
            },
        )
        onnx_path = self.run.tempdir.joinpath("model.onnx")
        torch.onnx.export(
            model=best_model,
            args=(self.run.dummy_input.cpu(),),
            f=str(onnx_path),
            input_names=["input"],
            output_names=["output"],
        )
        return onnx_path

    def add_dataset(self) -> None:
        if self.run.buffer is None:
            return
        dataset_path = self.run.tempdir.joinpath("buffer.pt")
        torch.save(obj=self.run.buffer.state_dict(), f=dataset_path)
        hf_dataset_path = f"{self.hf_data_dir}/buffer.pt"
        logger.info(f"uploading dataset to huggingface at {hf_dataset_path}")
        self.dataset_operations.append(
            CommitOperationAdd(
                path_in_repo=hf_dataset_path,
                path_or_fileobj=dataset_path,
            ),
        )
