from __future__ import annotations

from typing import TYPE_CHECKING, Any

from lightning.pytorch.loggers import MLFlowLogger

if TYPE_CHECKING:
    from pathlib import Path


class LitRLLogger(MLFlowLogger):
    def __init__(
        self,
        save_dir: str | Path,
        tags: dict[str, Any] | None = None,
        *,
        log_model: bool = True,
    ) -> None:
        super().__init__(
            experiment_name="Default",  # MLflow's own experiment, where runs and their artifacts share a folder
            tracking_uri=str(save_dir),
            save_dir=str(save_dir),
            tags=tags,
            log_model=log_model,
        )
        self._save_dir = str(save_dir)

    @property
    def save_dir(self) -> str:
        return self._save_dir
