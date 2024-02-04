def gen_dataset():
    from litrl.algo.mcts.agent import MCTSAgent
    import uuid
    from litrl.common.agent import RandomMultiAgent
    from loguru import logger
    from litrl.env.make import make_multiagent
    from torchrl.data import LazyMemmapStorage
    from torchrl.data.replay_buffers.replay_buffers import TensorDictReplayBuffer
    from huggingface_hub import CommitOperationAdd, HfApi, login
    import os
    from litrl.common.huggingface import DATASET_REPO_TYPE
    import torch
    from tensordict import tensorclass
    import pickle
    import sys
    from pathlib import Path
    # from tqdm.auto import tqdm

    print(os.environ["HUGGINGFACE_TOKEN"])
    mcts_agent=MCTSAgent()
    random_agent = RandomMultiAgent()
    env = make_multiagent("connect_four")
    env.reset(seed=123)

    @tensorclass
    class Experience:
        obs: torch.Tensor
        mask: torch.Tensor
        action: torch.Tensor
        visits: torch.Tensor
        root_values: torch.Tensor
        next_obs: torch.Tensor
        reward: torch.Tensor
        terminated: torch.Tensor
        truncated: torch.Tensor

    BUFFER_SIZE = 10_000
    buffer = TensorDictReplayBuffer(
        storage=LazyMemmapStorage(max_size=BUFFER_SIZE),
        batch_size=32,
    )
    actions = list(range(7))
    import tqdm
    logger.remove()
    logger.add(sys.stdout, level="INFO")

    progress_bar = tqdm.tqdm(total = BUFFER_SIZE-len(buffer))
    done=True

    while len(buffer) < BUFFER_SIZE:
        if done:
            mcts_agent.reset(env)
            obs = env.observe(env.agent_selection)
        # compute
        mcts_agent.get_action(env)
        #explore
        action = random_agent.get_action(env)
        stats = mcts_agent.mcts.root.get_stats(actions)
        mcts_agent.step(env, action)
        next_obs, reward, terminated,truncated, _= env.last()
        done= terminated or truncated
        buffer.extend(Experience(
            obs=torch.tensor(obs["observation"]).flatten().unsqueeze(0),
            mask=torch.tensor(obs["action_mask"]).unsqueeze(0),
            action=torch.tensor(action).unsqueeze(0),
            visits=torch.tensor(stats.visit_distribution).unsqueeze(0),
            root_values=torch.tensor(stats.scores).unsqueeze(0),
            reward=torch.tensor(reward).unsqueeze(0),
            terminated=torch.tensor(terminated).unsqueeze(0),
            truncated=torch.tensor(truncated).unsqueeze(0),
            next_obs=torch.tensor(next_obs["observation"]).flatten().unsqueeze(0),
            batch_size=(1,),
        ))  # pylint: disable=no-member
        obs=next_obs
        progress_bar.update()

        hf_api = HfApi(
            token=os.environ.get("HUGGINGFACE_TOKEN")
        )
    tempdir = Path.cwd().joinpath("temp", "huggingface", "mcts")
    tempdir.mkdir(parents=True, exist_ok=True)
    dataset_path = tempdir.joinpath("buffer.pickle")
    with dataset_path.open("wb") as f:
        pickle.dump(obj=buffer, file=f)
    hf_dataset_path = f"mcts/{uuid.uuid4()}/buffer.pickle"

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

if __name__ == "__main__":
    for _ in range(20):
        gen_dataset()