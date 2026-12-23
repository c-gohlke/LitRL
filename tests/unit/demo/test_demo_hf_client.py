from __future__ import annotations

from typing import TYPE_CHECKING, Generator

import pytest

from demo.backend.src import app as app_module
from tests.fixtures.demo.fastapi import FastapiFixtures

if TYPE_CHECKING:
    from pathlib import Path

    from fastapi.testclient import TestClient

ENV_ID = "LunarLander-v2"
VIDEO = b"not really a video"


class FakeHuggingFaceClient:
    """Stands in for the real client, which lists the model repo and downloads videos when created."""

    created = 0
    video_path: Path

    def __init__(self) -> None:
        type(self).created += 1
        self.mp4_paths = {ENV_ID: self.video_path}


class TestHuggingFaceClient(FastapiFixtures):
    @pytest.fixture(autouse=True)
    def _fake_client(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Generator[None, None, None]:
        FakeHuggingFaceClient.created = 0
        FakeHuggingFaceClient.video_path = tmp_path.joinpath("demo.mp4")
        FakeHuggingFaceClient.video_path.write_bytes(VIDEO)
        monkeypatch.setattr(app_module, "HuggingFaceClient", FakeHuggingFaceClient)
        app_module.get_hf_client.cache_clear()
        yield
        app_module.get_hf_client.cache_clear()  # do not leave the fake behind for other tests

    def test_client_is_created_once_for_all_requests(self, client: TestClient) -> None:
        for _ in range(3):
            response = client.get(url="/get_huggingface_video", params={"env_id": ENV_ID})
            assert response.status_code == 200
            assert response.content == VIDEO
        assert FakeHuggingFaceClient.created == 1
