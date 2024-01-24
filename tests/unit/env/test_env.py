from litrl.env.connect_four import ConnectFour
from tests.fixtures.env.connect_four import ConnectFourFixtures


class TestEnv(ConnectFourFixtures):
    def test_copy(self, connect_four: ConnectFour) -> None:
        actions = [0, 1, 0, 1, 0, 1, 2]
        for action in actions:
            connect_four.step(action)
            new_env = connect_four.copy()
            assert len(connect_four.__dict__) == len(new_env.__dict__)
            for (og_key, og_val), (new_key, new_val) in zip(
                connect_four.__dict__.items(),
                new_env.__dict__.items(),
            ):
                assert og_key == new_key
                assert og_val == new_val
                # integers and None are singletons in python. strings are flyweights
                if og_val is not None and not isinstance(og_val, int) and not isinstance(og_val, str):
                    assert id(og_val) != id(new_val)
