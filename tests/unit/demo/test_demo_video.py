import pytest

# The backend imports its own modules as `src.*`.
from src.huggingface.get_files import pick_video

RUN_DIR = "models/ConnectFour-v3/AlphaGo/run1"
OTHER_RUN_VIDEO = "models/ConnectFour-v3/AlphaGo/run10/demo.mp4"


def test_demo_video_is_preferred() -> None:
    files = [f"{RUN_DIR}/actor_random-epoch-3.mp4", f"{RUN_DIR}/demo.mp4", f"{RUN_DIR}/demo.gif"]
    assert pick_video(files, RUN_DIR) == f"{RUN_DIR}/demo.mp4"


def test_validation_video_is_used_without_a_demo_video() -> None:
    files = [
        OTHER_RUN_VIDEO,
        f"{RUN_DIR}/critic_random-epoch-35.mp4",
        f"{RUN_DIR}/actor_random-epoch-35.mp4",
        f"{RUN_DIR}/model.onnx",
    ]
    assert pick_video(files, RUN_DIR) == f"{RUN_DIR}/actor_random-epoch-35.mp4"
    assert pick_video(list(reversed(files)), RUN_DIR) == f"{RUN_DIR}/actor_random-epoch-35.mp4"


def test_run_without_video_is_reported() -> None:
    with pytest.raises(FileNotFoundError, match=RUN_DIR):
        pick_video([OTHER_RUN_VIDEO, f"{RUN_DIR}/model.onnx"], RUN_DIR)
