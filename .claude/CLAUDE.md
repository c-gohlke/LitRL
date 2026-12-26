# LitRL

Reinforcement learning library on PyTorch Lightning, configured with YAML files read into pydantic schemas, logged to MLflow and
published to the Hugging Face Hub. `demo/` holds a FastAPI backend and an Ionic/React frontend for the Connect Four
demo.

## How to work

- **Simplest fix first.** Solve what was asked with the least code. No speculative options, abstractions or error
  handling for cases that cannot happen.
- **Surgical changes.** Every changed line traces back to the request. Don't tidy neighbouring code in the same PR;
  mention it instead.
- **Say it in the config.** When behaviour depends on a choice (network type, entropy target, ...), make it a
  required config value in `litrl/config/` and its schema in `litrl/schema/`. Don't infer it from shapes or fall back
  to an in-code default.
- **Verify, then claim.** Reproduce a bug with a test before fixing it. In the PR, separate what was run from what
  was not.
- **Show that it improves.** A change to a config value or to an algorithm comes with evidence that the results get
  better: in the PR, a screenshot of the validation curve before the change next to one after it, from runs that
  differ only in that change (see the `benchmarking` skill). Without that evidence the PR stays a draft.

## Layout

```text
litrl/           the library
litrl/config/    one complete YAML config per run (<model>_<env>.yaml), shipped in the wheel
litrl/schema/    pydantic schemas of the configs; unknown keys are rejected
demo/backend/    FastAPI service; imports its own modules as `src.*`
demo/frontend/   Ionic/React app
scripts/         lint, test and deploy entrypoints
tests/           unit | integration, fixtures in tests/fixtures
notebooks/       examples; outputs are cleared with scripts/notebooks/clean_outputs.sh
```

## Commands

Python 3.13, `uv` only.

| Task | Command |
|------|---------|
| Install | `uv sync --locked --extra test --extra lint` |
| All tests | `HF_MODEL_REPO=c-gohlke/LitRL HF_DATASET_REPO=c-gohlke/LitRL uv run python -m scripts.test.test_pipeline` |
| One linter | `uv run python -m scripts.lint.<ruff\|black\|mypy\|pylint\|bandit> --pipeline` |
| Train | `uv run python -m litrl --config=<model>_<env>` |
| Frontend checks | `npm ci && npx tsc --noEmit && npx vitest run && npm run build` in `demo/frontend` |

Iterate fast: while working, run only the tests and linters that cover the change. CI runs the full suite and all
five linters on every push, so push early and let it do the full run. A PR is ready once CI is green.

## Pull requests

The description opens with what the reviewer needs to decide: the context, the why and the problem it fixes, in a few
bullets. Relevant but non-critical information (what was run and what was not, configs to reproduce a run, logs,
follow-ups) goes below in foldable `<details>` sections, one per topic, each with a `<summary>` that names its content:

````markdown
<details>
<summary>Verification</summary>

- Ran: `uv run pytest tests/unit/test_replay_buffer.py`
- Not run: the integration suite

</details>
````

## Conventions

- **Value scale.** Game outcomes are in [-1, 1] everywhere. Convert as late as possible, where a formula needs
  another range (`outcome_to_value` for UCB).
- **Types.** mypy strict is the reference. A `type: ignore` names its error code and, when not obvious, why.
- **Enums over strings.** A value that is one of a fixed set of names (a model, a network type) is an `Enum`, not a
  `str` or a `Literal`. Use `.value` only where the name leaves Python, such as a path or a config file.
- **Logging.** `loguru` only, no `print` in the library.
- **Tests.** Assert on outputs, not only that nothing raised. Don't add a test for a trivial change. Test file
  basenames are unique across the repo: test directories are not packages, so a duplicate breaks collection for the
  whole suite.

## Comments and docstrings

Code should explain itself; if it can be written more plainly, do that instead of commenting it. Add a comment only
when the reason is not visible in the code, and keep docstrings in proportion to the function.

A comment describes the code as it is now. It never says what the code is not, what it used to be, or what it
replaced. That history belongs in the commit message and the PR description.

- Wrong: `# No tqdm bar here: it recurses with Lightning's progress bar in a notebook.` above a `logger.info` call.
  The reader sees a log line; the bar that is gone is the PR's story, not the code's.
- Wrong: `# uses run_id, not experiment_id` when `experiment_id` appears nowhere.
- Right: `# Observations stay on the CPU for the replay buffer; the networks may be elsewhere.`
