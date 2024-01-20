from typing import TYPE_CHECKING

from fastapi.testclient import TestClient

from fixtures.fastapi import FastapiFixtures

if TYPE_CHECKING:
    from litrl.env.typing import GymId


class TestGame(FastapiFixtures):
    def test_get_gif(self, client: TestClient) -> None:
        env_id: GymId = "CartPole-v1"
        data = {"env_id": env_id}
        response = client.post(url="/game", params=data)
        assert response.status_code == 200
        assert response.headers["content-type"] == "video/mp4"
