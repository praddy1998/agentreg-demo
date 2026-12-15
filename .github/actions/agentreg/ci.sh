#!/bin/sh
# SPDX-License-Identifier: Apache-2.0
# CI run, used by action.yml: replay every case with the base branch's agent setup ("base") and with the
# checked-out one ("pr"), print a markdown report, post it as one PR comment (updated on each push), exit 1 on regression.
# Run from the repo root. Env (all optional except BASE_REF):
#   BASE_REF     git ref of the base setup, e.g. origin/main
#   CASES        case files, default "cases/*.json"
#   SETUP_PATHS  files/dirs that make up the agent setup, default "CLAUDE.md AGENTS.md GEMINI.md .claude"
#   AGENT MODEL RUNS   replay --agent, --model, --runs (default claude, CLI default, 1)
#   JUDGE        claude|codex|gemini to also judge each run, or none (default: the checks alone are the gate)
#   PR           pull request number: post the report there with `gh` (needs GH_TOKEN, GITHUB_REPOSITORY)
set -u
: "${BASE_REF:?set BASE_REF, e.g. origin/main}"
CASES=${CASES:-cases/*.json}
SETUP_PATHS=${SETUP_PATHS:-CLAUDE.md AGENTS.md GEMINI.md .claude}
AGENT=${AGENT:-claude} RUNS=${RUNS:-1} JUDGE=${JUDGE:-none}
AR="$(cd "$(dirname "$0")" && pwd)/agentreg.py"
REPO=$(pwd)
W=$(mktemp -d "${RUNNER_TEMP:-${TMPDIR:-/tmp}}/agentreg.XXXXXX")

# Snapshot both setups. One path at a time: git archive fails outright if any named path is missing.
mkdir -p "$W/base" "$W/pr" "$W/work"
for f in $SETUP_PATHS; do
  if git cat-file -e "$BASE_REF:$f" 2>/dev/null; then git archive "$BASE_REF" "$f" | tar -x -C "$W/base"; fi
  if [ -e "$f" ]; then cp -R "$f" "$W/pr/"; fi
done

# Replay from a scratch dir so runs/ never lands in the user's repo.
n=0
for c in $CASES; do
  [ -f "$c" ] || continue
  n=$((n + 1))
  case "$c" in /*) case_path=$c ;; *) case_path="$REPO/$c" ;; esac
  for v in base pr; do
    (cd "$W/work" && python3 "$AR" replay "$case_path" --repo "$REPO" --agent "$AGENT" ${MODEL:+--model "$MODEL"} \
      --runs "$RUNS" --label "$v" --setup "rm -rf $SETUP_PATHS; cp -R '$W/$v/.' .") || true
  done
done
if [ "$n" = 0 ]; then echo "agentreg: no case files match $CASES" >&2; exit 1; fi

if [ "$JUDGE" != none ]; then
  for r in "$W"/work/runs/*.json; do python3 "$AR" judge "$r" --judge "$JUDGE" >/dev/null || true; done
fi

# shortcut: one variant pair (base vs pr); matrix of models/agents is a later feature
(cd "$W/work" && python3 "$AR" report runs/*.json --baseline base) > "$W/report.md"
code=$?
{ echo "<!-- agentreg -->"; echo "## agentreg: agent setup regression check"; echo
  echo "$n case(s), agent \`$AGENT\`${MODEL:+, model \`$MODEL\`}, $RUNS run(s) each. \`base\` = setup from \`$BASE_REF\`, \`pr\` = this branch."
  echo; cat "$W/report.md"; } > "$W/comment.md"
cat "$W/comment.md"
if [ -n "${GITHUB_STEP_SUMMARY:-}" ]; then cat "$W/comment.md" >> "$GITHUB_STEP_SUMMARY"; fi

if [ -n "${PR:-}" ]; then
  api="repos/$GITHUB_REPOSITORY/issues"
  id=$(gh api "$api/$PR/comments" --paginate --jq '.[] | select(.user.type == "Bot" and (.body | startswith("<!-- agentreg -->"))) | .id' | head -n 1)
  if [ -n "$id" ]; then gh api -X PATCH "$api/comments/$id" -F body=@"$W/comment.md" >/dev/null
  else gh api "$api/$PR/comments" -F body=@"$W/comment.md" >/dev/null; fi || echo "agentreg: could not post the PR comment" >&2
fi
exit $code
