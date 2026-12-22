---
name: launch-org
description: Use when the user wants to launch, start, relaunch, check on, or stop the agent org in this repo (the chief scientist plus researchers in a tmux grid, defined in org/). Examples - "launch the org", "start the research agents with 5 researchers", "is the org running?", "stop the org".
---

# Launch the agent org

Start (or stop) the agent org defined in `org/`: one chief scientist and N researchers, each a Claude Code session in
its own git worktree and its own pane of a tmux session. `org/README.md` describes the design; this skill is the
procedure for running it.

## Arguments

- A number: how many researchers to start (default 3).
- `stop`: close the session instead of launching.
- `status`: only report whether the org is running.

## Launch

1. **Find the launcher.** It is `org/launch.sh` under `git rev-parse --show-toplevel`. If it is missing there, the org
   scaffold is not on this branch: say so and stop. Do not copy it in from elsewhere.
2. **Check prerequisites.** `command -v tmux claude`. If either is missing, tell the user what to install and stop.
3. **Check for a running org.** `tmux has-session -t "${ORG_SESSION:-litrl-org}"`. If the session exists, do not
   launch a second one. List its agents (step 6) and give the attach command.
4. **Check the mission.** Read the `## Mission` and `## Metric` sections of `org/program.md`.
   - If the user gave a mission in this conversation, write it (and the metric) into `org/program.md` first, and show
     them what you wrote.
   - If both sections still say `_None yet._` and the user gave none, launching is still fine, but the agents will sit
     idle. Say that in one line before launching. Never invent a mission.
5. **Launch.** Run `org/launch.sh <N>`. It creates any missing `org-<agent>` worktrees and starts the tmux session
   detached. If it refuses because of the 10-worktree cap, report the count and offer the `cleanup-worktrees` skill
   or a smaller N. Do not remove worktrees yourself to make room.
6. **Verify.** Run
   `tmux list-panes -s -t "${ORG_SESSION:-litrl-org}" -F '#{@agent} #{pane_current_command} #{pane_current_path}'`
   and confirm there is one pane per agent and none is sitting at a bare shell (`zsh`, `bash`). A pane left at a
   shell means that agent failed to start: read it with `tmux capture-pane -p -t <pane>` and report the error.
7. **Hand over.** Tell the user to run `tmux attach -t litrl-org` in their own terminal (you cannot attach for them),
   that the chief is the top-left pane, and that each agent will ask them for permissions in its own pane.

## Options

Pass these as environment variables in front of `org/launch.sh` only when the user asks for them:

- `ORG_SESSION`: tmux session name, to run a second org side by side.
- `ORG_BASE`: ref that new agent branches start from (default `origin/main`).
- `ORG_CLAUDE_ARGS`: extra flags for every agent, such as `--model <name>` or `--permission-mode <mode>`. Never add a
  flag that loosens permissions on your own initiative.

## Talking to a running org

From this session you can message an agent with
`ORG_SESSION=litrl-org org/bin/nudge <agent> "<one line>"`; it arrives marked `[from human]`. Normally the user gives
the chief its instructions and the chief assigns the researchers, so nudge researchers directly only when asked.

## Stop

Run `org/launch.sh --stop`. This closes the tmux session and ends the agents' sessions; worktrees, `org/<agent>`
branches and the files in `.claude/org/` are kept, and the next launch reuses them.

Do not delete `org-<agent>` worktrees or `org/*` branches as part of stopping. They may hold unmerged results; removing
them follows the staleness rules in the `cleanup-worktrees` skill, and anything not stale needs the user's say-so.
