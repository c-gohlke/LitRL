"""Generate MCTS datasets for AlphaGo and upload them when a dataset repository is configured."""
import sys

from loguru import logger

from litrl.model.alphago.gen_dataset import gen_dataset

N_DATASETS = 20
DATASET_STEPS = 10_000

if __name__ == "__main__":
    logger.remove()
    logger.add(sys.stdout, level="INFO")
    for dataset in range(N_DATASETS):
        gen_dataset(buffer_size=DATASET_STEPS, seed=2 * dataset)  # a dataset uses its seed and the next one
