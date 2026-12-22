# Agent org

A small research org of Claude Code agents: one **chief scientist** that delegates, and N **researchers** that do the
work. Each agent runs in its own git worktree, in its own pane of a tiled tmux session, and you supervise from the grid.

No research program is set yet. Until `program.md` has a mission, a launched org sits idle.

## Layout

| Path                  | What it is                                                                    |
| --------------------- | ----------------------------------------------------------------------------- |
| `program.md`          | The org's "source code": mission, metric, constraints, processes              |
| `roles/chief.md`      | The chief scientist's role                                                    |
| `roles/researcher.md` | The researchers' role                                                         |
| `launch.sh`           | Creates the worktrees and starts the tmux grid                                |
| `bin/agent`           | Starts one agent with its role and the program appended to its system prompt  |
| `bin/nudge`           | Types a one-line message into another agent's pane                            |

At runtime the org also uses, in the primary checkout (both are gitignored):

- `.claude/worktrees/org-<agent>`: one worktree per agent, on branch `org/<agent>`. Agents are `chief`, `r1`, `r2`, ...
- `.claude/org/`: the shared directory agents talk through: `tasks/<agent>.md`, `reports/<agent>.md`, `standup.md`,
  `log.md`.

## How work flows

1. You write the mission and metric in `program.md` and launch the org.
2. The chief writes a task file for each researcher and nudges them.
3. Each researcher works on its own branch, writes a report file, and nudges the chief.
4. The chief checks the evidence, merges what is kept into `org/chief`, logs the decision, and assigns the next task.

Agents never push or open pull requests on their own; `org/chief` is yours to review and take from.

## Running it

Requires `tmux` and the `claude` CLI. From a Claude Code session in this repo, the `launch-org` skill
(`.claude/skills/launch-org/`) runs these steps for you.

```bash
org/launch.sh            # chief + 3 researchers
org/launch.sh 5          # chief + 5 researchers
tmux attach -t litrl-org
org/launch.sh --stop     # close the session; worktrees and branches are kept
```

Relaunching reuses the existing `org-<agent>` worktrees and branches. Launch refuses to go past 10 worktrees under
`.claude/worktrees/`.

Options, as environment variables:

- `ORG_SESSION`: tmux session name (default `litrl-org`).
- `ORG_BASE`: ref that new agent branches start from (default `origin/main`).
- `ORG_CLAUDE_ARGS`: extra flags for every Claude session, for example `--model` or `--permission-mode`.

Each new worktree starts without a virtual environment. Install the project in a worktree before its agent needs to run
code (`make install-test`).
