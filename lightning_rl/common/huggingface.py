from lightning import LightningModule, Trainer
from lightning.pytorch.callbacks import ModelCheckpoint
from loguru import logger
from huggingface_hub import HfApi, CommitOperationAdd, login, metadata_eval_result
from huggingface_hub.repocard import metadata_save
import os
from pathlib import Path
import torch
import uuid

THRESHOLD = -1

class HuggingfaceCallback(ModelCheckpoint):
    def __init__(self, *args, **kwargs):
        self.model_id = kwargs.pop("model_id", uuid.uuid4().hex)
        super().__init__(*args, **kwargs)
        login(token=os.environ.get("HUGGINGFACE_TOKEN"), add_to_git_credential=True, new_session=False)
        
    def add_metadata(self)->Path:
        metadata = metadata_eval_result(
            model_pretty_name="mock",
            task_pretty_name="reinforcement-learning",
            task_id="reinforcement-learning",
            metrics_pretty_name="mean_reward",
            metrics_id="mean_reward",
            metrics_value="mock +/- mock",
            dataset_pretty_name="mock",
            dataset_id="mock",
        )
        metadata["tags"] = ["reinforcement-learning", "connect-four", "pytorch", "custom-implementation", "generic"]
        readme_path = Path().joinpath("temp", "README.md")
        metadata_save(readme_path, metadata)
        return readme_path
    
    def teardown(self) -> None:
        if self.best_model_score is None or self.best_model_score < THRESHOLD:
            logger.debug(f"No model to upload: {self.best_model_score}")
            return

        onnx_path = Path().joinpath("temp", "model.onnx")
        torch.onnx.export(
            self.actor, self.obs, onnx_path, input_names=["input"], output_names=["output"],
        )
        # TODO readme, mp4, plot
        api = HfApi()
        operations = [
            CommitOperationAdd(path_in_repo=f"models/{self.model_id}/{Path(self.best_model_path).name}", path_or_fileobj=self.best_model_path),
            CommitOperationAdd(path_in_repo=f"models/{self.model_id}/model.onnx", path_or_fileobj=onnx_path),
            # CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=readme_path),
        ]
        api.create_commit(
            repo_id="c-gohlke/connect4SAC",
            operations=operations,
            commit_message="Upload my model weights and license"
        )
        return super().teardown()