from conftest import HydraFixtures
from litrl.common.schema import ConfigSchema
from litrl.train import train

class TestTraining(HydraFixtures):
    def test_sac_lunar(self, config_schema: ConfigSchema)->None:
        train(config_schema)
