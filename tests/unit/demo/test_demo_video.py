import pytest

# The backend imports its own modules as `src.*`.
from src.huggingface.get_files import pick_video

RUN_DIR = "models/ConnectFour-v3/AlphaGo/run1"
OTHER_RUN_VIDEO = "models/ConnectFour-v3/AlphaGo/run10/demo.mp4"


def test_first_video_by_name_is_picked() -> None:
    files = [
        OTHER_RUN_VIDEO,
        f"{RUN_DIR}/critic_random-epoch-35.mp4",
        f"{RUN_DIR}/actor_random-epoch-35.mp4",
        f"{RUN_DIR}/model.pt",
    ]
    assert pick_video(files, RUN_DIR) == f"{RUN_DIR}/actor_random-epoch-35.mp4"
    assert pick_video(list(reversed(files)), RUN_DIR) == f"{RUN_DIR}/actor_random-epoch-35.mp4"


def test_videos_of_other_epochs_are_not_picked() -> None:
    files = [
        f"{RUN_DIR}/mlruns/artifacts/videos/rl_video-epoch-0.mp4",
        f"{RUN_DIR}/rl_video-epoch-50.mp4",
    ]
    assert pick_video(files, RUN_DIR) == f"{RUN_DIR}/rl_video-epoch-50.mp4"


def test_run_without_video_is_reported() -> None:
    with pytest.raises(FileNotFoundError, match=RUN_DIR):
        pick_video([OTHER_RUN_VIDEO, f"{RUN_DIR}/model.pt"], RUN_DIR)
