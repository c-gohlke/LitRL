from litrl.common.hydra import get_config
from litrl.train import train


class TestSmokeTraining:
    def test_sac_lunar(self) -> None:
        config_schema = get_config("lunar_lander", "sac", overrides=[])
        train(config_schema)

    def test_sac_breakout(self) -> None:
        config_schema_breakout = get_config("breakout", "sac", overrides=[])
        train(config_schema_breakout)
