from __future__ import annotations

import os
import sys
import uuid
from pathlib import Path
from typing import Any, cast

import torch
import tqdm
from huggingface_hub import CommitOperationAdd, HfApi
from loguru import logger

from litrl.algo.mcts.agent import MCTSAgent
from litrl.common.agent import RandomMultiAgent
from litrl.common.huggingface import DATASET_REPO_TYPE
from litrl.env.make import make_multiagent
from litrl.model.alphago.experience import Experience


def upload_to_huggingface(experience: Experience) -> None:
    hf_api = HfApi(
        token=os.environ.get("HUGGINGFACE_TOKEN"),
    )
    tempdir = Path.cwd().joinpath("temp", "huggingface", "mcts")
    tempdir.mkdir(parents=True, exist_ok=True)
    dataset_path = tempdir.joinpath("experience.pt")
    with dataset_path.open("wb") as f:
        torch.save(obj=experience, f=f)
    hf_dataset_path = f"mcts_experience/{uuid.uuid4()}/experience.pt"
    logger.info(hf_dataset_path)
    operations = [
        CommitOperationAdd(
            path_in_repo=hf_dataset_path,
            path_or_fileobj=dataset_path,
        ),
    ]
    hf_api.create_commit(
        repo_id=os.environ["HF_DATASET_REPO"],
        repo_type=DATASET_REPO_TYPE,
        operations=operations,
        commit_message="Upload dataset",
    )


def gen_dataset(buffer_size: int = 10_000) -> Experience:
    mcts_agent = MCTSAgent()
    random_agent = RandomMultiAgent[Any, Any, Any, Any]()
    env = make_multiagent("ConnectFour-v3")
    env.reset(seed=123)

    done = True
    experience_list: list[Experience] = []
    for _ in tqdm.tqdm(range(buffer_size)):
        if done:
            mcts_agent.reset(env)
            obs = env.observe(env.agent_selection)
        # compute
        mcts_agent.get_action(env)
        # explore
        action = random_agent.get_action(env)
        if mcts_agent.mcts is None:
            raise ValueError
        stats = mcts_agent.mcts.root.get_stats()
        root_value = stats.root_value if env.agent_selection == "player_0" else 1 - stats.root_value
        mcts_agent.step(env, action)
        next_obs, reward, terminated, truncated, _ = env.last()
        done = terminated or truncated
        experience_list.append(
            Experience(  # type: ignore[call-arg]
                obs=torch.tensor(obs["observation"]).flatten().unsqueeze(0),
                mask=torch.tensor(obs["action_mask"]).unsqueeze(0),
                action=torch.tensor(action).unsqueeze(0),
                visits=torch.tensor(stats.visit_distribution).unsqueeze(0),
                root_value=torch.tensor(root_value).unsqueeze(0),
                reward=torch.tensor(reward).unsqueeze(0),
                terminated=torch.tensor(terminated).unsqueeze(0),
                truncated=torch.tensor(truncated).unsqueeze(0),
                next_obs=torch.tensor(next_obs["observation"]).flatten().unsqueeze(0),
                batch_size=(1,),
            ),
        )  # pylint: disable=no-member
        obs = next_obs
    return torch.stack(experience_list)  # type: ignore[arg-type]


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--buffer-size", default=10_000)
    parser.add_argument("--loops", default=1)
    args = parser.parse_args()
    logger.remove()
    logger.add(sys.stdout, level="INFO")
    for _ in range(args.loops):
        experience = gen_dataset(args.buffer_size)
        upload_to_huggingface(experience)
