---
name: benchmarking
description: Use when asked to benchmark, retrain or compare LitRL models (e.g. "benchmark SAC on CartPole", "compare these two configs", "how does lr affect LunarLander"). Covers how to launch runs, how to read the results back from MLflow by filtering on the config, and the traps that make results wrong or incomparable.
---

# Benchmarking LitRL models

A benchmark is a set of training runs that differ only in the config values under test.
Every run is logged to MLflow, and the config is what you filter on to pick the runs to compare.
There is no separate benchmark script: a run is `python -m litrl` with Hydra overrides.

## How results are recorded

- **Store**: a file-based MLflow store at `temp/mlruns`, relative to the directory the run was started from.
  Hydra's copy of the config and overrides is in `temp/hydra/<run_id>/`.
- **Metrics**: `val_reward` (once per epoch), `episode_reward` and `epoch`. The x axis is the training step.
- **Config as params**: the whole `model.cfg` block is logged as MLflow params named `cfg/<key>`,
  nested keys with slashes: `cfg/lr`, `cfg/seed`, `cfg/env_id`, `cfg/buffer/batch_size`.
- **Config as tags**: `config/default.yaml` defines `tags.model` (`model._target_`), `tags.env` (`model.cfg.env_id`) and `tags.run_id`,
  and `load_path: latest` searches on them (`litrl/common/mlflow.py`). Runs made before #72 do not carry them (trap 1).
- **Checkpoint**: the best one, in `temp/mlruns/<experiment_id>/<run_id>/checkpoints/`, named `val_reward=…__epoch=…__step=….ckpt`.

## Run

Work from one directory for the whole benchmark (see the store trap below).

```bash
env -u HF_MODEL_REPO -u HF_DATASET_REPO \
  uv run -m litrl env=cartpole model=sac load_path=null \
  model.cfg.seed=1 trainer.max_epochs=10
```

- `env=` is a file in `config/env/`, `model=` a file in `config/model/`.
- Any config value can be overridden: `model.cfg.lr=3e-4`, `trainer.limit_train_batches=1000`.
- One epoch is `trainer.limit_train_batches` steps (default 5000). Validation and `val_reward` come once per epoch.
- For a comparison, give every variant the same budget and the same set of seeds, and change only the value under test.
- Runs are independent processes, so variants can be started in parallel as background commands.
  The progress bar floods a log file; pipe it through `tr '\r' '\n' | grep --line-buffered -v "it/s"`.
- Before a long run, check that the config works with a short one: `trainer.max_epochs=1 trainer.limit_train_batches=200`.

## Read the results

Filter on the config. Param values are strings and keys with a slash need backticks.

```python
import os
os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
import mlflow

mlflow.set_tracking_uri("temp/mlruns")
runs = mlflow.search_runs(
    search_all_experiments=True,
    filter_string=(
        "params.`cfg/env_id` = 'CartPole-v1' AND params.`cfg/lr` = '0.0001' "
        "AND attributes.status = 'FINISHED'"
    ),
)
print(runs[["run_id", "params.cfg/seed", "metrics.val_reward", "metrics.epoch"]])

# The learning curve and the best value of one run
history = mlflow.MlflowClient().get_metric_history(run_id, "val_reward")
best = max(m.value for m in history)
```

To browse instead:

```bash
MLFLOW_ALLOW_FILE_STORE=true uv run mlflow ui --backend-store-uri "$PWD/temp/mlruns" --port 5001
```

Report a comparison as mean and spread over seeds per variant, with the budget and the run ids, and say whether you compared the final or the best `val_reward`.

## Traps

1. **Runs made before #72 have no config tags.** Until then the logger did not write `tags.env`, `tags.model` and `tags.run_id` to the run, so a tag filter silently skips older runs (unless they were tagged by hand). `params.cfg/...` is on every run and is the safer filter. The model class is only in `tags.model`, not in the params.
2. **`load_path` defaults to `latest`.** A new run then resumes from the last earlier run with the same model and env tags that logged more than 10 epochs, so it is not a fresh run and its curve does not start at zero. Always pass `load_path=null` in a benchmark.
3. **The default budget is 500 epochs of 5000 steps.** At roughly 5 to 6 minutes per epoch for SAC on a laptop CPU that is about two days. Set `trainer.max_epochs` on purpose.
4. **The seed is fixed at 123.** Repeating a command gives a repeat, not a second sample. Vary `model.cfg.seed`.
5. **Hugging Face uploads.** With `HF_MODEL_REPO` or `HF_DATASET_REPO` set, the checkpoint callback uploads the run to that repository. Unset both for benchmark runs unless publishing is the point.
6. **The store path is relative.** `temp/mlruns` resolves against the current directory, so each worktree has its own store. Start runs and query them from the same directory, or pass an absolute path when querying.
7. **MLflow refuses the file store outside LitRL.** `import litrl` sets `MLFLOW_ALLOW_FILE_STORE=true`; a standalone script or `mlflow ui` has to set it itself or fails with a "maintenance mode" error.
8. **Param filters compare strings.** ``params.`cfg/lr` = '1e-4'`` matches nothing; the stored value is `'0.0001'`. Look the exact string up in the `params.*` columns of an unfiltered `search_runs` first.
9. **Resolving the config creates a run.** `run_id: ${mlflow:null}` starts an MLflow run as soon as the config is composed, including through `litrl.common.hydra.get_config` in a script or test. These runs have no params and no metrics. The param filter drops them; an unfiltered listing shows them.
10. **Killed and live runs look the same.** Both have status `RUNNING` and no end time. Filter on `attributes.status = 'FINISHED'`, or check that the process is alive before reading a `RUNNING` run as in progress.
11. **`metrics.val_reward` in `search_runs` is the last value, not the best.** Use `get_metric_history` for the best value or the curve. The checkpoint file name carries the best value.
12. **`metrics.epoch > 10` is part of the `latest` lookup.** Short benchmark runs are never picked up as a checkpoint to resume from. That is fine for benchmarks, and surprising when a short run was meant to be continued.
