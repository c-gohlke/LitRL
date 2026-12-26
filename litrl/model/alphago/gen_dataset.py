from __future__ import annotations

import os
import uuid
from pathlib import Path
from typing import Any

import numpy as np
import torch
from huggingface_hub import CommitOperationAdd, HfApi
from loguru import logger

from litrl.algo.mcts.agent import MCTSAgent
from litrl.algo.mcts.mcts_config import MCTSConfig
from litrl.algo.mcts.rollout import VanillaRollout
from litrl.common.agent import RandomMultiAgent
from litrl.common.huggingface import DATASET_REPO_TYPE
from litrl.env.make import make_multiagent
from litrl.env.typing import PettingZooId
from litrl.model.alphago.experience import Experience


def upload_to_huggingface(experience: Experience) -> None:
    repo_id = os.environ.get("HF_DATASET_REPO")
    if not repo_id:
        logger.warning("HF_DATASET_REPO is not set, the generated MCTS dataset is not uploaded")
        return
    hf_api = HfApi(
        token=os.environ.get("HUGGINGFACE_TOKEN"),
    )
    tempdir = Path.cwd().joinpath("temp", "huggingface", "mcts")
    tempdir.mkdir(parents=True, exist_ok=True)
    dataset_path = tempdir.joinpath("experience.pt")
    with dataset_path.open("wb") as f:
        torch.save(obj=experience, f=f)
    hf_dataset_path = f"mcts_experience/{uuid.uuid4()}/experience.pt"
    logger.info(f"Uploading the MCTS dataset; train on it with model.cfg.dataset={hf_dataset_path}")
    operations = [
        CommitOperationAdd(
            path_in_repo=hf_dataset_path,
            path_or_fileobj=dataset_path,
        ),
    ]
    hf_api.create_commit(
        repo_id=repo_id,
        repo_type=DATASET_REPO_TYPE,
        operations=operations,
        commit_message="Upload dataset",
    )


def gen_dataset(buffer_size: int, *, seed: int) -> Experience:
    """Play `buffer_size` random moves and record the MCTS statistics of each position; `seed` fixes the dataset."""
    mcts_agent = MCTSAgent(
        MCTSConfig(simulations=50, evaluation_strategy=VanillaRollout(RandomMultiAgent(np.random.default_rng(seed)))),
    )
    random_agent = RandomMultiAgent[Any, Any, Any, Any](np.random.default_rng(seed + 1))
    env = make_multiagent(PettingZooId.CONNECT_FOUR)
    env.reset(seed=seed)

    actions = list(range(7))

    done = True
    experience_list: list[Experience] = []
    log_every = max(buffer_size // 10, 1)
    for step in range(buffer_size):
        if step % log_every == 0:
            logger.info(f"Generating the MCTS dataset: step {step} of {buffer_size}")
        if done:
            mcts_agent.reset(env)
            obs = env.observe(env.agent_selection)
        # compute
        mcts_agent.get_action(env)
        # explore
        action = random_agent.get_action(env)
        if mcts_agent.mcts is None:
            raise ValueError
        stats = mcts_agent.mcts.root.get_stats(actions)
        mcts_agent.step(env, action)
        next_obs, reward, terminated, truncated, _ = env.last()
        done = terminated or truncated
        experience_list.append(
            Experience(  # type: ignore[call-arg]
                obs=torch.tensor(obs["observation"]).flatten().unsqueeze(0),
                mask=torch.tensor(obs["action_mask"]).unsqueeze(0),
                action=torch.tensor(action).unsqueeze(0),
                visits=torch.tensor(stats.visit_distribution).unsqueeze(0),
                root_value=torch.tensor(stats.root_value).unsqueeze(0),
                reward=torch.tensor(reward).unsqueeze(0),
                terminated=torch.tensor(terminated).unsqueeze(0),
                truncated=torch.tensor(truncated).unsqueeze(0),
                next_obs=torch.tensor(next_obs["observation"]).flatten().unsqueeze(0),
                batch_size=(1,),
            ),
        )  # pylint: disable=no-member
        obs = next_obs
    experience: Experience = torch.stack(experience_list)  # type: ignore[assignment,arg-type]
    upload_to_huggingface(experience)
    return experience
