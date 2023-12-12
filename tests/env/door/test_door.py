import pytest
from lightning_rl.env.door import DoorEnv

class TestDoorEnv:
    @pytest.fixture()
    def env(self)->DoorEnv:
        return DoorEnv()
    
    def test_rewards(self, env: DoorEnv)->None:
        obs, reward, terminated, truncated, info = env.step(0)
        assert obs == DoorEnv.DUMMY_OBSERVATION
        assert reward == 0
        assert not terminated
        assert not truncated
        assert info == {}