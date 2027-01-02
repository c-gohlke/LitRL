---
name: benchmarking
description: Use when asked to benchmark, retrain or compare LitRL models (e.g. "benchmark SAC on CartPole", "compare these two configs", "how does lr affect LunarLander"). Covers what to check before a run, how to launch runs, how to read the time spent on self-play, training and validation, how to watch and report on them while they train, how to read the results back from MLflow by filtering on the config, and the traps that make results wrong or incomparable. Also use when asked to run, log or look at a unit commitment day (e.g. "run the MILP agent on a day", "show me the unit commitment run", "open the dashboard").
---

# Benchmarking LitRL models

A benchmark is a set of training runs that differ only in the config values under test.
Every run is logged to MLflow, and the config is what you filter on to pick the runs to compare.
There is no separate benchmark script: a run is `python -m litrl` with `key=value` overrides.

## How results are recorded

- **Store**: a file-based MLflow store at `~/mlflow` (`trainer.logger.save_dir` in the config), shared by every checkout and worktree.
- **Metrics**: `val_reward` (once per epoch; for Expert Iteration only in the epochs that play all `val_opponents`, every 10th by default) and `epoch` for every model. SAC and MASAC add `episode_reward`,
  `critic_loss`, `td_error_q1` and `td_error_q2` (each critic's mean absolute TD error, in Q units), `actor_loss`, `alpha`,
  `target_entropy`, `entropy`, `q` and `logits_std` (0 when the policy no longer looks at the state),
  Expert Iteration `actor_loss`, `critic_loss`, the same two losses on self-play games that validation plays and that are never
  trained on (`val_actor_loss`, `val_critic_loss`: far above the training losses when the networks memorise the buffer), `actor_effective_moves`, one reward per validation pairing (`actor_reward_mcts_250`), the same reward in each seat
  (`actor_reward_mcts_250_player_0`; `player_0` moves first) and, per epoch of self-play,
  `self_play_effective_moves` (1 to 7: how many moves the search spreads its simulations over) and `self_play_game_length`.
  Every model also logs, once per epoch, `seconds_epoch`, `seconds_self_play`, `seconds_training` and `seconds_validation` (see "Check where the time goes").
  The x axis is the training step.
- **Config as params**: the `model.cfg` block is logged as MLflow params named `cfg/<key>` and the `env` block as `env_cfg/<key>`,
  nested keys with slashes: `cfg/lr`, `cfg/seed`, `cfg/buffer/batch_size`, `env_cfg/id`.
- **Config as tags**: `run_tags` (`litrl/train.py`) sets `tags.model` (`model.id`), `tags.env` (`env.id`),
  and `load_path: latest` searches on them (`litrl/common/mlflow.py`).
- **Checkpoint**: the best one, in `~/mlflow/<experiment_id>/<run_id>/checkpoints/`, named `val_reward=…__epoch=…__step=….ckpt`.
  The experiment id is `0` only when MLflow created the store directory itself; in a directory that already existed it is a long generated number.

## Before a run

Do these in order. Each one has cost a run or a night when skipped.

1. **Update the checkout.** `git fetch` and compare with `origin/main` before reading a config or starting a run:
   a stale checkout trains old code and old values.
2. **Check the machine.** `uptime` and `sysctl -n hw.ncpu` for the load, `memory_pressure | tail -1` for the free memory,
   `pmset -g batt` for the power, `pgrep -fl "python.* -m litrl"` for the runs of other sessions.
   Don't start when the load is above the number of cores, free memory is below 15%, or the laptop is on battery; say why instead.
3. **Smoke-test the exact command.** Run it with `trainer.max_epochs=1 trainer.limit_train_batches=200` and a scratch
   `trainer.logger.save_dir`, and read the result: the run ends without error, logs its metrics, and writes a checkpoint.
   Expert Iteration logs `val_reward` and writes a checkpoint only every 10th epoch: smoke-test it with `trainer.max_epochs=10`.
   For SAC and MASAC also read `logits_std` over a few thousand steps: at 0 the policy is dead and the long run is pointless.
4. **Start the new functionality first.** The variant under test runs before any baseline (see `CLAUDE.md`). Until its
   results are meaningful and the change is a candidate for merging, don't run a comparison: refer to previous runs,
   a reference that costs no new experiment.
5. **Time the first epoch, then give the ETA** as steps per hour and hours to the end of the budget.
6. **Check where the time goes** (next section) once the first epoch has ended; for Expert Iteration, the first 10.

## Check where the time goes

Every run logs the wall-clock seconds of each epoch and of its phases. Read them as shares of `seconds_epoch`:

| Metric | What it covers | Share of `seconds_epoch` |
|--------|----------------|--------------------------|
| `seconds_training` | the gradient steps and the target network's update | at least 30%, look into it if below 80% |
| `seconds_self_play` | collecting experience: Expert Iteration's search games; in SAC and MASAC the policy's action, the env step and the opponent's move | at most 80%, note it if above 40% |
| `seconds_validation` | the validation games and the upload of their videos | at most 10% |
| the rest | sampling batches, logging, checkpoints | no limit, look into it if above 10% |

`seconds_epoch` runs from the end of the previous epoch to the end of this one. The warm start comes before the first epoch and is
in none of them: it is paid once.

```python
client = mlflow.MlflowClient()


def total(metric: str, epochs: slice) -> float:
    return sum(point.value for point in client.get_metric_history(run_id, metric)[epochs])


epochs = slice(0, 10)
for phase in ("self_play", "training", "validation"):
    print(phase, f"{total(f'seconds_{phase}', epochs) / total('seconds_epoch', epochs):.1%}")
```

- **Sum over whole validation cycles.** Expert Iteration plays an opponent only every `every_n_epochs` epochs: read a
  window of 10 epochs, not one.
- **Read it again once the policy is good.** Validation episodes get longer: a Breakout episode is over once five balls are
  lost, quickly at first, and lasts as long as the policy keeps them in play.
- **Runs side by side distort the shares.** Compare runs that had the machine to themselves, or say which ran together.
- **Outside the limits, report the split and propose a change before the run goes on for the night.** Validation: fewer
  `val_episodes`, a cheaper opponent, a higher `every_n_epochs` or longer epochs. Self-play: fewer `self_play_games` or
  `self_play_simulations`, or longer epochs. These change the results, so they need the evidence that `CLAUDE.md` asks
  for and the same value in every variant of a comparison. A faster search or env needs neither.
- **Self-play above 40% is expected only with a very slow simulator.** Note the share in the report.

The limits are this project's targets for one process that does everything in turn. Published practice, for comparison:

- Validation: none during training in CleanRL's `sac_atari.py`; a third of all agent steps in Dopamine's DQN.
- With a search: self-play takes most of the compute and runs in parallel with the training. MuZero used 32 TPUs for
  self-play and 8 for training on Atari.

## Run

```bash
uv run -m litrl --config=sac_cartpole load_path=null \
  model.cfg.seed=1 trainer.max_epochs=10
```

- By default benchmark runs upload to Hugging Face: keep `HF_MODEL_REPO` and `HUGGINGFACE_TOKEN` set.
  If the repo variable is missing the run still trains and only logs a warning that the upload is skipped.
- `--config=` is a file in `litrl/config/`, named `<model>_<env>`, that holds every value of the run.
- Any config value can be overridden: `model.cfg.lr=3e-4`, `trainer.limit_train_batches=1000`.
- One epoch is `trainer.limit_train_batches` steps (default 5000). Validation and `val_reward` come once per epoch.
- For a comparison, give every variant the same budget and the same set of seeds, and change only the value under test.
- Queue the variants under test first. Rerun the baseline last, and only when the results are meaningful and a variant
  is a candidate for merging (see `CLAUDE.md`); until then refer to previous runs, which cost no new experiment.
- Runs are independent processes, so variants can be started in parallel as background commands: at most 5 at a time,
  the rest queued. Watch the load and the memory while they run and stop the newest runs when either gets too high (see `CLAUDE.md`).
  The progress bar floods a log file; pipe it through `tr '\r' '\n' | grep --line-buffered -v "it/s"`.

## While a run trains

Report every 30 minutes without being asked, and at once when the run stops or reaches its goal.

- **Get woken, don't poll.** Start a background command that sleeps in a loop and exits after 30 minutes or when the
  run's process is gone or the goal is reached, and start it again after each report. Check the process by its pid:
  a `pgrep` pattern also matches the shell that runs it.
- **Each report gives:** the step and the share of the budget done; the last validations next to a previous run's at
  the same steps; the best value so far; the health metrics below; the load, the free memory and the power.
- **Each report ends with a hypothesis:** is the run stable, on which evidence, and if not, what is the likely cause
  and what would address it. Say what the next report should show if the hypothesis holds.
- **Stop only what the hypothesis condemns.** A run that is slow but healthy keeps going. A run with a dead policy or a
  diverging loss is stopped, changed and restarted, and the report says what changed.

Signs that a SAC or MASAC run is unstable, and what addressed them on Breakout:

| Sign | Meaning | What to try |
|------|---------|-------------|
| `logits_std` at 0, `val_reward` flat | the policy ignores the state: the actor's units died | a larger initial signal (He weights for `cnn`) |
| `alpha` rising for tens of thousands of steps, `q` / `alpha` constant | the entropy bonus drowns the reward and the temperature has no grip | a lower or annealed entropy target |
| `critic_loss` rising | read `td_error_q1` / `q` first: when the ratio is steady the critic is fine and `q` itself grows | what makes `q` grow, usually `alpha` |
| `entropy` far from `target_entropy` for a long time | the temperature cannot reach its target | another target, then the learning rate |
| `episode_reward` rising, `val_reward` flat | validation is noisy or lags | more `val_episodes`, more steps before judging |

## Read the results

Filter on the config. Param values are strings and keys with a slash need backticks.

```python
import os
from pathlib import Path
os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
import mlflow

mlflow.set_tracking_uri(str(Path.home() / "mlflow"))
runs = mlflow.search_runs(
    search_all_experiments=True,
    filter_string=(
        "params.`env_cfg/id` = 'CartPole-v1' AND params.`cfg/lr` = '0.0001' "
        "AND attributes.status = 'FINISHED'"
    ),
)
print(runs[["run_id", "params.cfg/seed", "metrics.val_reward", "metrics.epoch"]])

# The learning curve and the best value of one run
run_id = runs["run_id"][0]
history = mlflow.MlflowClient().get_metric_history(run_id, "val_reward")
best = max(m.value for m in history)
```

To browse instead:

```bash
MLFLOW_ALLOW_FILE_STORE=true uv run mlflow ui --backend-store-uri "$HOME/mlflow" --port 5001
```

Report a comparison as mean and spread over seeds per variant, with the budget and the run ids, and say whether you compared the final or the best `val_reward`.

## Unit commitment days

A unit commitment day is not a training run: there is no config in `litrl/config/` for it and `python -m litrl` does not
play it. Two scripts log a day and show it.

```bash
uv sync --locked --extra dashboard
uv run python -m scripts.unit_commitment.run --seed 1 --save-dir ~/mlflow
uv run python -m scripts.unit_commitment.dashboard --save-dir ~/mlflow --port 8050
```

- **`run`** plays one day with the MILP agent and logs it as one MLflow run. The seed picks the day among the env's
  scenarios: the same seed is the same day, so compare agents over the same set of seeds.
- **What a run holds**: `tags.env = 'UnitCommitment-v0'` and `tags.agent`; `params.seed`; the day's cost in $ as
  `cost/Total`, `cost/Fuel`, `cost/Start-up` and `cost/Imbalance`; the artifact `unit_commitment/day.json` with the
  demand of each bus (MW), the output of each generator (MW) and the cost by component ($) for each hour; the artifact
  `unit_commitment/network.json` with one plotly figure per hour (`hours`), the network in that hour of the plan the
  MILP makes before the first hour.
- **Read it back** by the tag. A filter on a metric with a slash needs backticks: ``metrics.`cost/Total` < 200000``.

  ```python
  runs = mlflow.search_runs(search_all_experiments=True, filter_string="tags.env = 'UnitCommitment-v0'")
  print(runs[["run_id", "tags.agent", "params.seed", "metrics.cost/Total"]])
  day = mlflow.artifacts.load_dict(f"runs:/{runs['run_id'][0]}/unit_commitment/day.json")
  ```

- **`dashboard`** is a Dash app that lists these runs, the one started last first, and draws the chosen one: the totals
  of the day, the output of each generator under the demand, the cost of each hour by component, and the network in the
  hour chosen with a slider: what each bus produces and demands, its imbalance, and what each line carries. It lists the runs
  again when the page is reloaded, so a day logged while it runs shows up without a restart.
- **To show a day, log it and open the dashboard**; don't draw the figures by hand. Use a scratch `--save-dir` for a day
  that is only a test, so the shared store holds the days that are meant to be compared.
- **The dashboard listens on `127.0.0.1`.** A browser on another machine needs the port forwarded
  (`ssh -L 8050:127.0.0.1:8050 <host>`), as for the MLflow UI.

## Judge a comparison

A difference counts only when it holds on converged curves and is larger than the spread between seeds.

- **Train until the curves flatten.** Compare the mean of the last epochs, not a window in the middle of the climb.
  MASAC on Connect Four at 15 epochs showed a threshold change ahead by 0.2 on each of three seeds; at 35 epochs the gap was gone.
  If the curves still rise at the end of the budget, say so and don't call a winner.
- **Count the validation games.** One point of `val_reward` is the mean of `model.cfg.val_episodes` games.
  With 20 games of a win/loss outcome a point moves by about ±0.2 on its own; raise `val_episodes` or average over epochs.
- **Know how slow the reference is.** CleanRL's discrete SAC scores about 2 on Breakout at 100,000 steps and about 340 at
  5 million. A variant judged at 150,000 steps of such an env is judged on noise: compare where the reference has started to climb.
- **Check the mechanism, not only the score.** When a change is meant to trigger something (an opponent switch, a schedule),
  read the logged metrics of both variants to see when it triggered. The baseline may do it too, only later.
- **Plot the per-epoch mean over seeds for each variant.** Draw it with plotly from the logged values, with a title, axis titles
  and a legend that names each variant, and upload the image to the PR. Don't use a `mermaid` chart: it cannot name its lines.

## Traps

1. **The default budget is 500 epochs of 5000 steps.** At roughly 5 to 6 minutes per epoch for SAC on a laptop CPU that is about two days; SAC on Breakout frames takes about 15 minutes per epoch (20,000 steps per hour), so about five days. Set `trainer.max_epochs` on purpose.
2. **The seed is fixed at 123.** Repeating a command gives a repeat, not a second sample. Vary `model.cfg.seed`.
3. **The store is shared.** Runs of every branch and worktree land in `~/mlflow`, so filter on the config and on `tags.mlflow.source.git.branch` when branches differ in behaviour.
4. **MLflow refuses the file store outside LitRL.** `import litrl` sets `MLFLOW_ALLOW_FILE_STORE=true`; a standalone script or `mlflow ui` has to set it itself or fails with a "maintenance mode" error.
5. **Param filters compare strings.** ``params.`cfg/lr` = '1e-4'`` matches nothing; the stored value is `'0.0001'`. Look the exact string up in the `params.*` columns of an unfiltered `search_runs` first.
6. **Killed and live runs look the same.** Both have status `RUNNING` and no end time. Filter on `attributes.status = 'FINISHED'`, or check that the process is alive before reading a `RUNNING` run as in progress.
7. **`metrics.val_reward` in `search_runs` is the last value, not the best.** Use `get_metric_history` for the best value or the curve. The checkpoint file name carries the best value.
8. **A seed pins a run, not a comparison.** Two runs with the same config, seed and code on the same machine log the same metrics at every step, so a second sample needs another seed. Runs of two variants with the same seed are still not a matched pair: their curves part as soon as the changed value takes effect. Compare the variants over the same set of seeds.
9. **A run resumes from its best checkpoint, not from its last epoch.** Only the best checkpoint is saved. `load_path=<checkpoint>` continues from it as a new MLflow run that saves a checkpoint only if it beats the score it started from. It keeps the replay buffer and the random streams. A SAC or MASAC run also keeps the training episode in progress, MASAC training opponent included. `trainer.max_epochs` counts the checkpoint's epochs too. `load_path=latest` picks the checkpoint itself: among the runs of the store with the same `tags.model`, `tags.env` and config `tags` that have a checkpoint, the one that ended last, however short; a run with no end time (killed, or still training) is taken only when none of them ended, the one started last first. It logs the run and the checkpoint it picked and fails when there is none.
10. **Parallel runs share the CPU.** Six MASAC Connect Four runs side by side take about 3.4 minutes per epoch each on a laptop. Time the first epochs before giving an ETA.
11. **A sleeping laptop pauses the runs.** They resume on wake, with nothing in the logs to show the gap; `pmset -g log | grep -E " Sleep  | Wake  "` shows it. Start long runs under `caffeinate -i -s` and keep the machine on power: neither flag prevents the sleep of a closed lid or of a low battery, which has cost whole nights.
12. **A run can be killed for memory.** Claude Code stops background commands when the system is critically short of memory. Resume from the checkpoint and report it; don't count the run as done.
13. **A resumed run is a new MLflow run.** Its curve continues under another run id, so a plot of one training has to join the runs, and steps between the checkpoint and the stop are trained twice.
