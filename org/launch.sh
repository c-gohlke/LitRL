#!/usr/bin/env bash
# Launch the agent org: one chief scientist and N researchers, each in its own git worktree
# and its own pane of a tiled tmux session.
#
# Usage: org/launch.sh [N_RESEARCHERS]      (default 3)
#        org/launch.sh --stop               (close the tmux session; worktrees are kept)
#
# Environment:
#   ORG_SESSION      tmux session name                     (default litrl-org)
#   ORG_BASE         ref new agent branches start from     (default origin/main)
#   ORG_CLAUDE_ARGS  extra flags for every claude session  (default none)
#   ORG_AGENT_CMD    program to run in place of claude     (default claude)
set -euo pipefail

MAX_WORKTREES=10

session="${ORG_SESSION:-litrl-org}"
base="${ORG_BASE:-origin/main}"

command -v tmux >/dev/null || { echo "launch: tmux is not installed (brew install tmux)" >&2; exit 1; }

if [[ "${1:-}" == "--stop" ]]; then
    tmux kill-session -t "$session"
    echo "Stopped tmux session '$session'. Worktrees and branches are untouched."
    exit 0
fi

n="${1:-3}"
[[ "$n" =~ ^[1-9][0-9]*$ ]] || { echo "launch: N_RESEARCHERS must be a positive integer" >&2; exit 2; }

org_src="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# The primary checkout, whichever worktree this script is run from.
repo_root="$(dirname "$(git -C "$org_src" rev-parse --path-format=absolute --git-common-dir)")"
worktrees="$repo_root/.claude/worktrees"
org_dir="$repo_root/.claude/org"

if tmux has-session -t "$session" 2>/dev/null; then
    echo "launch: tmux session '$session' already exists; attach with: tmux attach -t $session" >&2
    exit 1
fi

agents=(chief)
for i in $(seq 1 "$n"); do
    agents+=("r$i")
done

missing=0
for agent in "${agents[@]}"; do
    [[ -d "$worktrees/org-$agent" ]] || missing=$((missing + 1))
done
existing="$(git -C "$repo_root" worktree list --porcelain | grep -c "^worktree $worktrees/" || true)"
if (( existing + missing > MAX_WORKTREES )); then
    echo "launch: needs $missing new worktrees but $existing already exist under $worktrees (cap $MAX_WORKTREES)" >&2
    exit 1
fi

mkdir -p "$org_dir/tasks" "$org_dir/reports"

for agent in "${agents[@]}"; do
    path="$worktrees/org-$agent"
    [[ -d "$path" ]] && continue
    if git -C "$repo_root" show-ref --verify --quiet "refs/heads/org/$agent"; then
        git -C "$repo_root" worktree add -q "$path" "org/$agent"
    else
        git -C "$repo_root" worktree add -q -b "org/$agent" "$path" "$base"
    fi
    echo "Created worktree $path on branch org/$agent"
done

start_agent() {
    local pane="$1" agent="$2"
    tmux set-option -p -t "$pane" @agent "$agent"
    tmux send-keys -t "$pane" "$(printf 'ORG_AGENT=%q ORG_AGENTS=%q ORG_DIR=%q ORG_SESSION=%q %q' \
        "$agent" "${agents[*]}" "$org_dir" "$session" "$org_src/bin/agent")" Enter
}

pane="$(tmux new-session -d -s "$session" -n org -c "$worktrees/org-chief" -P -F '#{pane_id}')"
tmux set-option -t "$session" pane-border-status top
tmux set-option -t "$session" pane-border-format ' #{@agent} '
start_agent "$pane" chief

for agent in "${agents[@]:1}"; do
    pane="$(tmux split-window -t "$session:org" -c "$worktrees/org-$agent" -P -F '#{pane_id}')"
    # Re-tile after every split so the next one always has room.
    tmux select-layout -t "$session:org" tiled
    start_agent "$pane" "$agent"
done

tmux select-pane -t "$session:org.0"

echo "Org running: ${agents[*]}"
echo "Attach with: tmux attach -t $session"
