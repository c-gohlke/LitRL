from litrl.model.alphago.gen_dataset import gen_dataset

N_STEPS = 20


class TestGenDataset:
    def test_gen_dataset(self) -> None:
        experience = gen_dataset(N_STEPS)
        assert len(experience) == N_STEPS