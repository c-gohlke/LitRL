from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from fastapi.testclient import TestClient

    from litrl.env.typing import GymId
from tests.fixtures.demo.fastapi import FastapiFixtures


class TestPublishedVideos(FastapiFixtures):
    """Reads the published model repository, so it needs the network."""

    @pytest.mark.parametrize("env_id", ["CartPole-v1", "LunarLander-v2", "ConnectFour-v3"])
    def test_get_video(self, client: TestClient, env_id: GymId) -> None:
        data = {"env_id": env_id}
        response = client.get(url="/get_huggingface_video", params=data)
        assert response.status_code == 200
        assert response.headers["content-type"] == "video/mp4"
