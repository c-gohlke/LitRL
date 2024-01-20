from typing import Any

from fastapi.testclient import TestClient

from fixtures.fastapi import FastapiFixtures
from fixtures.mcts import MCTSFixtures


class TestMCTS(MCTSFixtures, FastapiFixtures):
    def test_winning_play3(self, client: TestClient, mcts_data_3: dict[str, Any]) -> None:
        response = client.post("/", json=mcts_data_3)
        assert response.status_code == 200
        assert response.json() == 3

    def test_winning_play4(self, client: TestClient, mcts_data_4: dict[str, Any]) -> None:
        response = client.post("/", json=mcts_data_4)
        assert response.status_code == 200
        assert response.json() == 4
