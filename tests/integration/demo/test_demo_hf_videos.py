from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from litrl.env.typing import GymId, PettingZooId

if TYPE_CHECKING:
    from fastapi.testclient import TestClient


class TestPublishedVideos:
    """Reads the published model repository, so it needs the network."""

    @pytest.mark.parametrize("env_id", [GymId.CARTPOLE, GymId.LUNAR_LANDER, PettingZooId.CONNECT_FOUR])
    def test_get_video(self, client: TestClient, env_id: GymId | PettingZooId) -> None:
        data = {"env_id": env_id.value}
        response = client.get(url="/get_huggingface_video", params=data)
        assert response.status_code == 200
        assert response.headers["content-type"] == "video/mp4"
