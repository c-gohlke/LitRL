from conftest import FastapiFixtures
from fastapi.testclient import TestClient
from litrl.env.typing import SingleAgentId

class TestGame(FastapiFixtures):
    def test_get_gif(self, client: TestClient)->None:
        env_id: SingleAgentId = "CartPole-v1"
        data = {"env_id": env_id}
        response = client.post(url="/game", params=data)
        assert response.status_code == 200
        assert response.headers["content-type"] == "video/mp4"