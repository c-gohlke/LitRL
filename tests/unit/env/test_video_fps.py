from pathlib import Path
from typing import Any

import imageio.v3 as iio
import numpy as np
import pytest

from litrl.common.agent import RandomMultiAgent
from litrl.common.config import get_unit_commitment_config
from litrl.env.make import make
from litrl.env.typing import GymId, PettingZooId


@pytest.mark.parametrize(
    ("env_id", "fps"),
    [
        (GymId.CARTPOLE, 50),
        (GymId.LUNAR_LANDER, 50),
        (GymId.UNIT_COMMITMENT, 2),
        (PettingZooId.CONNECT_FOUR, 2),
    ],
)
def test_validation_env_declares_its_frame_rate(env_id: Any, fps: int) -> None:
    env = make(env_id, val=True, opponent=RandomMultiAgent(np.random.default_rng(0)))
    assert env.metadata["render_fps"] == fps
    env.close()


def test_unit_commitment_video_plays_at_the_declared_frame_rate() -> None:
    env = make(GymId.UNIT_COMMITMENT, val=True)
    env.reset(seed=0, options={"record": True})
    generators = get_unit_commitment_config().generators
    all_on_without_flows = np.zeros_like(env.action_space.sample())
    all_on_without_flows[: len(generators)] = [generator.max_output for generator in generators]
    env.step(all_on_without_flows)
    env.stop_recording()
    (video,) = Path(env.video_folder).glob("*.mp4")
    assert iio.immeta(video, plugin="FFMPEG")["fps"] == env.metadata["render_fps"]
    env.close()
