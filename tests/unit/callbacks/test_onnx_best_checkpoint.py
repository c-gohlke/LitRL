from pathlib import Path

import numpy as np
import onnxruntime
import torch
from lightning.pytorch import Trainer
from lightning.pytorch.loggers import CSVLogger

from litrl.common.huggingface import HuggingfaceCallback
from tests.fixtures.lightning.boring import BoringValRewardLoggingActor


def test_exported_onnx_model_has_the_weights_of_the_best_checkpoint(tmp_path: Path) -> None:
    model = BoringValRewardLoggingActor()
    # The boring model logs its epoch as reward, so with "min" the first epoch is the best and the last is not.
    callback = HuggingfaceCallback(
        mode="min",
        model_name="layer",
        upload_dataset=False,
        upload_model=False,
        local_path=tmp_path,
    )
    trainer = Trainer(
        callbacks=[callback],
        logger=CSVLogger(tmp_path),
        max_epochs=3,
        enable_progress_bar=False,
        accelerator="cpu",
    )
    trainer.fit(model)
    assert "epoch=0" in Path(callback.best_model_path).stem

    callback.uploader.add_onnx_model(callback.best_model_path)
    (operation,) = callback.uploader.model_operations
    observation = torch.rand((32,))
    session = onnxruntime.InferenceSession(str(operation.path_or_fileobj))
    (exported,) = session.run(None, {"input": observation.numpy()})

    assert [path.stem for path in tmp_path.glob("*.onnx")] == [Path(callback.best_model_path).stem]

    best = BoringValRewardLoggingActor()
    best.load_state_dict(torch.load(callback.best_model_path, weights_only=False)["state_dict"])
    np.testing.assert_allclose(exported, best.layer(observation).detach().numpy(), rtol=1e-5)
    assert not np.allclose(exported, model.layer(observation).detach().numpy())
