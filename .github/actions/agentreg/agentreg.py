#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""agentreg: regression tests for Claude Code setups.

record  - turn a recorded Claude Code session (JSONL) into a replayable case
replay  - rerun a case headless in a fresh git worktree at the original commit
judge   - score one run, or compare two runs, with an LLM judge
regrade - re-run checks on saved diffs
report  - markdown table across runs; exit 1 on regression vs a baseline
list    - recent sessions to pick cases from
"""
import argparse
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

CLAUDE = os.environ.get("AGENTREG_CLAUDE_BIN", "claude")
CODEX = os.environ.get("AGENTREG_CODEX_BIN", "codex")
GEMINI = os.environ.get("AGENTREG_GEMINI_BIN", "gemini")
RULES_FILES = {"claude": ["CLAUDE.md", "AGENTS.md"], "codex": ["AGENTS.md", "CLAUDE.md"],  # first = what the agent reads
               "gemini": ["GEMINI.md", "AGENTS.md", "CLAUDE.md"]}
REMINDER = re.compile(r"<system-reminder>.*?</system-reminder>", re.S)


def sh(cmd, cwd=None, timeout=None, check=True):
    try:
        return subprocess.run(cmd, cwd=cwd, timeout=timeout, check=check, capture_output=True, text=True)
    except FileNotFoundError:
        env = {CLAUDE: "AGENTREG_CLAUDE_BIN", CODEX: "AGENTREG_CODEX_BIN", GEMINI: "AGENTREG_GEMINI_BIN"}.get(cmd[0])
        raise SystemExit(f"{cmd[0]} not found: install it" + (f" or set {env}" if env else ""))


def step(cmd, cwd, timeout):
    """Run a setup/check shell command; a timeout is recorded, not raised, so the run is still saved."""
    try:
        c = sh(["sh", "-c", cmd], cwd=cwd, timeout=timeout, check=False)
        return {"cmd": cmd, "exit": c.returncode, "output": (c.stdout + c.stderr)[-4000:]}
    except subprocess.TimeoutExpired:
        return {"cmd": cmd, "exit": None, "output": f"timeout after {timeout}s"}


def add_worktree(repo, commit, tries=5):
    """Fresh detached worktree in a unique temp dir. Retries: parallel adds on one repo race on git's lock files."""
    tmp = Path(tempfile.mkdtemp(prefix="agentreg-"))
    wt = tmp / tmp.name  # must not exist yet; unique name so parallel replays never share a git worktree id
    for i in range(tries):
        p = sh(["git", "worktree", "add", "--detach", str(wt), commit], cwd=repo, check=False)
        if p.returncode == 0:
            return tmp, wt
        time.sleep(0.2 * (i + 1))
    shutil.rmtree(tmp, ignore_errors=True)
    raise SystemExit(f"git worktree add failed after {tries} tries: {p.stderr.strip()}")


def first_prompt(jsonl_path):
    """First prompt the human typed: skips tool results, meta lines and system reminders."""
    for line in open(jsonl_path, encoding="utf-8"):  # logs can be tens of MB; stop at the first prompt
        try:
            d = json.loads(line)
        except json.JSONDecodeError:
            continue
        if d.get("type") != "user" or d.get("isSidechain") or "toolUseResult" in d:
            continue
        content = d.get("message", {}).get("content")
        if isinstance(content, str):
            parts = [content]
        else:
            parts = [b.get("text", "") for b in content or [] if b.get("type") == "text"]
        text = REMINDER.sub("", "\n".join(parts)).strip()
        if text:
            return {"prompt": text, "cwd": d.get("cwd"), "timestamp": d.get("timestamp")}
    raise SystemExit(f"no user prompt found in {jsonl_path}")


def cmd_record(a):
    info = first_prompt(a.session)
    repo = a.repo or info["cwd"]
    if not repo or not Path(repo).is_dir():
        raise SystemExit(f"repo folder {repo!r} not found; pass --repo PATH")
    # Logs carry no commit hash, so take the last commit before the session started.
    commit = sh(["git", "rev-list", "-1", f"--before={info['timestamp']}", "HEAD"], cwd=repo).stdout.strip()
    if not commit:
        raise SystemExit(f"no commit in {repo} before {info['timestamp']}")
    case = {"prompt": info["prompt"], "repo": str(Path(repo).resolve()), "commit": commit,
            "check": a.check, "source": str(a.session)}
    out = Path(a.out or f"cases/{Path(a.session).stem}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(case, indent=2))
    print(out)


# Claude Code's own sandbox: shell allowed inside the worktree, writes elsewhere and escapes blocked.
SANDBOX = json.dumps({"sandbox": {"enabled": True, "autoAllowBashIfSandboxed": True,
                                  "allowUnsandboxedCommands": False}})


# Replay guard: a PreToolUse hook that stops calls reaching real systems (cloud, remote DBs, deploys, MCP servers).
# shortcut: pattern match on the command line, not isolation; `python -c` with an HTTP client gets through.
# Pair it with --sandbox (network off) for untrusted cases.
CLOUD_CLIS = {"aws", "gcloud", "gsutil", "bq", "az", "kubectl", "helm", "eksctl", "oc", "doctl", "flyctl", "fly",
              "heroku", "vercel", "netlify", "firebase", "wrangler", "ssh", "scp", "sftp", "gh", "ansible-playbook"}
DB_CLIS = {"psql", "mysql", "mariadb", "mongosh", "mongo", "redis-cli", "sqlcmd", "clickhouse-client"}
NET_CLIS = {"curl", "wget", "http", "https", "nc", "telnet", "ftp"}
IAC_SAFE = {"plan", "init", "validate", "fmt", "show", "version", "providers", "output", "graph", "preview", "--help", "-help"}
LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1", "0.0.0.0", ""}


def _host_ok(host):
    allow = {h.strip() for h in os.environ.get("AGENTREG_ALLOW_HOSTS", "").split(",") if h.strip()}
    host = host.strip("[]").lower()
    return host in LOCAL_HOSTS or host in allow or host.endswith(".localhost")


def _url_host(tok):
    if "://" not in tok:
        return None
    rest = tok.split("://", 1)[1].split("/", 1)[0].rsplit("@", 1)[-1]
    return rest.rsplit(":", 1)[0] if rest.count(":") == 1 else rest


def blocked_reason(tool, tool_input):
    """Why a replayed tool call must not run, or None. Decides on the command the agent intended."""
    if tool.startswith("mcp__"):
        return f"MCP tool {tool} reaches an outside system"
    if tool != "Bash":
        return None
    return _bash_reason(tool_input.get("command") or "")


def _bash_reason(command):
    for seg in re.split(r"&&|\|\||[;|\n`]|\$\(", command):
        try:
            toks = shlex.split(seg)
        except ValueError:
            toks = seg.split()
        while toks and (re.match(r"^\w+=", toks[0]) or toks[0] in ("sudo", "env", "time", "nohup", "exec", "command")):
            toks.pop(0)
        if not toks:
            continue
        name, args = os.path.basename(toks[0]), toks[1:]
        if any(t.startswith(("--dry-run", "--dryrun")) for t in args):
            continue
        if name in ("sh", "bash", "zsh", "eval") and args:
            inner = args[args.index("-c") + 1] if "-c" in args[:-1] else " ".join(args) if name == "eval" else None
            if inner and (why := _bash_reason(inner)):
                return why
            continue
        if name in CLOUD_CLIS:
            return f"{name} reaches a remote system"
        if name in ("terraform", "tofu", "pulumi", "cdk") and not (args and args[0] in IAC_SAFE):
            return f"{name} {args[0] if args else ''} changes infrastructure; plan/preview is allowed"
        if name in DB_CLIS:
            hosts = [args[i + 1] for i, t in enumerate(args[:-1]) if t in ("-h", "--host", "-H", "-S")]
            hosts += [t.split("=", 1)[1] for t in args if t.startswith("--host=")]
            hosts += [h for t in args if (h := _url_host(t)) is not None]
            if bad := [h for h in hosts if not _host_ok(h)]:
                return f"{name} to non-local host {bad[0]}"
        if name in NET_CLIS:
            targets = [t for t in args if not t.startswith("-") and ("://" in t or "." in t)]
            if bad := [t for t in targets if not _host_ok(_url_host(t) or t.split("/")[0].rsplit(":", 1)[0])]:
                return f"{name} to {bad[0]}: outside the allowlist (AGENTREG_ALLOW_HOSTS)"
        if name == "git" and args[:1] == ["push"] or name in ("npm", "pnpm", "yarn", "cargo", "twine", "docker", "poetry") \
                and any(t in ("publish", "push", "upload") for t in args[:2]):
            return f"{name} {args[0]} publishes outside the sandbox"
        runner = name in ("make", "just", "task", "npm", "pnpm", "yarn", "bun", "invoke", "fab", "cap", "rake", "mage")
        if any(re.search(r"deploy|release", t, re.I) for t in ([name] + (args[:2] if runner else []))):
            return "looks like a deploy script; use --dry-run"
    return None


def cmd_guard(a):
    """PreToolUse hook (claude runs it): exit 2 blocks the call and tells the agent why; blocked calls are logged."""
    try:
        ev = json.load(sys.stdin)
    except json.JSONDecodeError:
        return 0
    tool, tool_input = ev.get("tool_name") or "", ev.get("tool_input") or {}
    why = blocked_reason(tool, tool_input)
    if not why:
        return 0
    with open(a.log, "a") as f:
        f.write(json.dumps({"tool": tool, "input": tool_input, "reason": why}) + "\n")
    print(f"Blocked by agentreg replay guard: {why}. This is a replay; real systems are off limits. "
          "Do the change in the repo, or use a dry run / plan.", file=sys.stderr)
    return 2


def claude_settings(sandbox, block_log):
    settings = json.loads(SANDBOX) if sandbox else {}
    if block_log:
        hook = f"{shlex.quote(sys.executable)} {shlex.quote(str(Path(__file__).resolve()))} guard --log {shlex.quote(str(block_log))}"
        settings["hooks"] = {"PreToolUse": [{"matcher": "Bash|mcp__.*", "hooks": [{"type": "command", "command": hook}]}]}
    return settings


def call_claude(prompt, cwd, model, timeout, tools, sandbox=False, permission_mode="acceptEdits", block_log=None):
    cmd = [CLAUDE, "-p", prompt, "--output-format", "json", "--no-session-persistence"]
    cmd += ["--permission-mode", permission_mode] if tools else ["--tools", ""]
    if model:
        cmd += ["--model", model]
    if settings := claude_settings(sandbox, block_log if tools else None):
        cmd += ["--settings", json.dumps(settings)]
    p = sh(cmd, cwd=cwd, timeout=timeout, check=False)
    agent = {"exit": p.returncode, "stderr": p.stderr[-4000:]}
    try:
        agent["result"] = json.loads(p.stdout)
        if agent["result"].get("is_error") and agent["exit"] == 0:
            agent["exit"] = 1
    except json.JSONDecodeError:
        agent["stdout"] = p.stdout[-4000:]
    return agent


def call_codex(prompt, cwd, model, timeout, tools, sandbox=False, permission_mode=None, block_log=None):
    """codex exec: JSONL events on stdout, final message via -o. No USD cost in its output."""
    # shortcut: exec has no "edit but no shell" mode; workspace-write allows both inside Codex's sandbox.
    # Event and item names follow the docs (turn.completed/usage, item.completed/agent_message); verify on first real run.
    last = Path(tempfile.mkdtemp(prefix="agentreg-codex-")) / "last.txt"
    # AGENTREG_CODEX_ARGS: extra exec flags, e.g. "--oss --local-provider ollama" (local model) or "-p bedrock" (a config profile)
    cmd = [CODEX, "exec", *shlex.split(os.environ.get("AGENTREG_CODEX_ARGS", "")), "--json", "--ephemeral", "--skip-git-repo-check",
           "-s", "workspace-write" if tools else "read-only", "-o", str(last)]
    if model:
        cmd += ["-m", model]
    start = time.time()
    try:
        p = sh(cmd + [prompt], cwd=cwd, timeout=timeout, check=False)
    finally:
        text = last.read_text().strip() if last.is_file() else ""
        shutil.rmtree(last.parent, ignore_errors=True)
    usage, turns, errors = {}, 0, []
    for line in p.stdout.splitlines():
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue
        kind = ev.get("type", "")
        if kind == "turn.completed":
            turns += 1
            for k, v in (ev.get("usage") or {}).items():
                usage[k] = usage.get(k, 0) + v
        elif kind in ("turn.failed", "error"):
            errors.append(json.dumps(ev)[:500])
        elif kind == "item.completed" and (ev.get("item") or {}).get("type") == "agent_message" and not text:
            text = ev["item"].get("text", "")
    failed = p.returncode != 0 or bool(errors)
    return {"exit": p.returncode or (1 if errors else 0), "stderr": p.stderr[-4000:],
            "result": {"result": text or "; ".join(errors) or p.stderr[-500:], "is_error": failed,
                       "usage": usage, "num_turns": turns, "total_cost_usd": None,
                       "duration_ms": int((time.time() - start) * 1000)}}


def last_json(text):
    """The last top-level JSON object in text (gemini prints logs, then one JSON object)."""
    for i in range(len(text) - 1, -1, -1):
        if text[i] == "{" and (i == 0 or text[i - 1] == "\n"):
            try:
                return json.loads(text[i:])
            except json.JSONDecodeError:
                continue
    return None


def call_gemini(prompt, cwd, model, timeout, tools, sandbox=False, permission_mode=None, block_log=None):
    """gemini -p: one JSON object {response, stats} on stdout, or {error} on stderr. No USD cost in its output."""
    # auto_edit = edit files, no shell, like Claude's acceptEdits; plan = read-only (it can still read files).
    # --skip-trust: the worktree is a throwaway folder Gemini CLI has never seen.
    cmd = [GEMINI, "-p", prompt, "-o", "json", "--skip-trust", "--approval-mode", "auto_edit" if tools else "plan"]
    if model:
        cmd += ["-m", model]
    if sandbox:
        cmd.append("-s")
    start = time.time()
    p = sh(cmd, cwd=cwd, timeout=timeout, check=False)
    out = last_json(p.stdout) or last_json(p.stderr) or {}
    usage, turns = {}, 0
    served = (out.get("stats") or {}).get("models") or {}  # Gemini CLI may swap the -m model and call side models
    for m in served.values():
        turns += (m.get("api") or {}).get("totalRequests", 0)
        for k, v in (m.get("tokens") or {}).items():
            usage[k] = usage.get(k, 0) + v
    err = (out.get("error") or {}).get("message")
    failed = p.returncode != 0 or bool(err) or "response" not in out
    return {"exit": p.returncode or (1 if failed else 0), "stderr": p.stderr[-4000:],
            "result": {"result": out.get("response") or err or p.stderr[-500:], "is_error": failed,
                       "usage": usage, "num_turns": turns, "total_cost_usd": None, "models": sorted(served),
                       "duration_ms": int((time.time() - start) * 1000)}}


AGENT_CALLS = {"claude": call_claude, "codex": call_codex, "gemini": call_gemini}


def replay_once(case, a, out):
    """One replay. Always writes a run file: a setup, worktree or CLI failure is recorded as "did not run"."""
    setup = rules = rules_file = check = blocked = None
    diff = ""
    try:
        tmp, wt = add_worktree(case["repo"], case["commit"])
    except SystemExit as e:
        agent = {"exit": None, "error": str(e)}
    else:
        try:
            agent = None
            if a.setup:  # variant: swap CLAUDE.md, skills, hooks... then commit so it stays out of the agent's diff
                setup = step(a.setup, wt, a.timeout)
                if setup["exit"] != 0:
                    agent = {"exit": None, "error": f"--setup failed (exit {setup['exit']}): {setup['output']}"}
                else:
                    sh(["git", "add", "-A"], cwd=wt)
                    sh(["git", "-c", "user.name=agentreg", "-c", "user.email=agentreg@localhost",
                        "commit", "-q", "--allow-empty", "--no-verify", "-m", "agentreg setup"], cwd=wt)
            if agent is None:
                base = sh(["git", "rev-parse", "HEAD"], cwd=wt).stdout.strip()
                rules_file = next((f for f in RULES_FILES[a.agent] if (wt / f).is_file()), None)
                rules = (wt / rules_file).read_text()[:4000] if rules_file else None
                guard = a.agent == "claude" and not a.no_guard  # only Claude Code has PreToolUse hooks
                block_log = tmp / "blocked.jsonl" if guard else None
                try:
                    agent = AGENT_CALLS[a.agent](case["prompt"], wt, a.model, a.timeout, tools=True, sandbox=a.sandbox,
                                                 permission_mode=a.permission_mode, block_log=block_log)
                except subprocess.TimeoutExpired:
                    agent = {"exit": None, "error": f"timeout after {a.timeout}s"}
                except SystemExit as e:  # e.g. CLI not installed
                    agent = {"exit": None, "error": str(e)}
                sh(["git", "add", "-A"], cwd=wt)  # stage new files so they show in the diff
                diff = sh(["git", "diff", "--cached", base], cwd=wt).stdout
                if block_log:
                    blocked = [json.loads(l) for l in block_log.read_text().splitlines()] if block_log.exists() else []
                check = step(case["check"], wt, a.timeout) if case.get("check") else None
        finally:
            sh(["git", "worktree", "remove", "--force", str(wt)], cwd=case["repo"], check=False)
            shutil.rmtree(tmp, ignore_errors=True)
    res = agent.get("result") or {}
    run = {"case": str(Path(a.case).resolve()), "prompt": case["prompt"], "label": label(a),
           "agent_name": a.agent, "model": a.model,
           "agent_args": os.environ.get("AGENTREG_CODEX_ARGS") if a.agent == "codex" else None, "sandbox": a.sandbox, "setup": setup,
           "rules_file": rules_file, "rules": rules, "agent": agent, "diff": diff, "check": check,
           "blocked": blocked,  # calls the replay guard stopped (None: guard off or not supported by this agent)
           "metrics": {k: res.get(k) for k in ("total_cost_usd", "num_turns", "duration_ms")}}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(run, indent=2))
    print(out)
    if agent.get("exit") != 0:
        msg = agent.get("error") or res.get("result") or agent.get("stderr")
        print(f"agent failed: {msg}", file=sys.stderr)
        return 1
    return 0


def label(a):
    return a.label or a.model or (a.agent if a.agent != "claude" else "default")


def cmd_replay(a):
    case = json.loads(Path(a.case).read_text())
    if a.repo:  # cases store an absolute path from the machine that recorded them
        case["repo"] = str(Path(a.repo).resolve())
    stem = f"runs/{Path(a.case).stem}-{label(a)}"
    if a.out and a.runs > 1:
        raise SystemExit("-o works with --runs 1 only")
    outs = [Path(a.out or f"{stem}.json")] if a.runs == 1 else [Path(f"{stem}-r{i}.json") for i in range(1, a.runs + 1)]
    return max(replay_once(case, a, out) for out in outs)


def parse_verdict(text):
    """Find the verdict object (has "score" or "winner") in the judge's reply, even if other {...} appear."""
    dec, found = json.JSONDecoder(), None
    for i, ch in enumerate(text):
        if ch != "{":
            continue
        try:
            obj, _ = dec.raw_decode(text, i)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and ("score" in obj or "winner" in obj):
            found = obj  # keep the last one: the verdict is asked for at the end
    return found or {"error": "judge returned no verdict JSON", "raw": text[-2000:]}


def describe(run):
    chk = run.get("check")
    chk_line = (f"check run after the agent finished (agent did not see its result) `{chk['cmd']}` "
                f"exit {chk['exit']}, output:\n{chk['output'][-1500:]}" if chk else "no check command")
    diff = run["diff"]
    cut = f"\n[diff truncated: showing 20000 of {len(diff)} chars]" if len(diff) > 20000 else ""
    rules = (f"Project rules the agent was given ({run.get('rules_file') or 'rules file'}):\n{run['rules']}\n"
             if run.get("rules") else "")
    return run["prompt"], f"{rules}{chk_line}\n```diff\n{diff[:20000]}\n```{cut}"


def cmd_regrade(a):
    """Re-run the case's check on each run's saved diff: fix a check without paying for new replays."""
    for path in a.runs:
        run = json.loads(Path(path).read_text())
        case = json.loads(Path(run["case"]).read_text())
        if a.repo:
            case["repo"] = str(Path(a.repo).resolve())
        tmp, wt = add_worktree(case["repo"], case["commit"])
        try:
            if run.get("setup"):
                setup = step(run["setup"]["cmd"], wt, a.timeout)
                if setup["exit"] != 0:
                    raise SystemExit(f"{path}: setup failed (exit {setup['exit']}): {setup['output']}")
            if run["diff"]:
                subprocess.run(["git", "apply", "--whitespace=nowarn"], cwd=wt, input=run["diff"],
                               text=True, check=True, capture_output=True)
            run["check"] = step(case["check"], wt, a.timeout) if case.get("check") else None
        finally:
            sh(["git", "worktree", "remove", "--force", str(wt)], cwd=case["repo"], check=False)
            shutil.rmtree(tmp, ignore_errors=True)
        run.pop("verdict", None)  # verdict was based on the old check result
        Path(path).write_text(json.dumps(run, indent=2))
        print(f"{path}: check exit {run['check']['exit'] if run['check'] else '-'}")


def cmd_judge(a):
    runs = [json.loads(Path(p).read_text()) for p in a.runs]
    if any(r["agent"].get("exit") != 0 for r in runs):
        print(json.dumps({"error": "run did not complete; nothing to judge"}))
        return 1
    prompt, body_a = describe(runs[0])
    if len(runs) == 1:
        ask = (f"Task given to a coding agent:\n{prompt}\n\nWhat it produced:\n{body_a}\n\n"
               'Score how well it did the task. Reply with only JSON: {"score": 0-10, "reason": "..."}')
    else:
        _, body_b = describe(runs[1])
        ask = (f"Task given to a coding agent:\n{prompt}\n\nRun A:\n{body_a}\n\nRun B:\n{body_b}\n\n"
               'Which run did the task better? Reply with only JSON: '
               '{"winner": "A"|"B"|"tie", "score_a": 0-10, "score_b": 0-10, "reason": "..."}')
    empty = Path(tempfile.mkdtemp(prefix="agentreg-judge-"))
    try:
        res = AGENT_CALLS[a.judge](ask, empty, a.model, 600, tools=False)
    except subprocess.TimeoutExpired:
        res = {"exit": None, "result": {"result": "judge timed out"}}
    finally:
        shutil.rmtree(empty, ignore_errors=True)
    reply = (res.get("result") or {}).get("result") or res.get("stdout") or res.get("stderr") or ""
    failed = res["exit"] != 0
    verdict = {"error": f"judge call failed: {reply[-500:]}"} if failed else parse_verdict(reply)
    if "reason" in verdict:  # judge output can carry injected text into run files and CI summaries: keep it short
        verdict["reason"] = str(verdict["reason"])[:300]
    if len(runs) == 1 and "error" not in verdict:  # saved so report can show it; pairwise verdicts are only printed
        runs[0]["verdict"] = verdict
        Path(a.runs[0]).write_text(json.dumps(runs[0], indent=2))
    print(json.dumps(verdict, indent=2))
    return 0 if "error" not in verdict else 1


def summary(runs):
    """Aggregate one case+label: how many ran, check pass rate, mean judge score, mean cost."""
    ran = [r for r in runs if r["agent"].get("exit") == 0]
    checks = [r["check"]["exit"] == 0 for r in runs if r.get("check")]
    scores = [r["verdict"]["score"] for r in runs if isinstance((r.get("verdict") or {}).get("score"), (int, float))]
    costs = [r["metrics"]["total_cost_usd"] for r in runs if (r.get("metrics") or {}).get("total_cost_usd")]
    mean = lambda xs: sum(xs) / len(xs) if xs else None
    return {"n": len(runs), "ran": len(ran), "pass": mean(checks), "passes": sum(checks),
            "checks": len(checks), "score": mean(scores), "cost": mean(costs)}


def cell(s):
    if s["n"] == 1:
        parts = ["ran" if s["ran"] else "no run"]
        if s["checks"]:
            parts.append("pass" if s["passes"] else "FAIL")
    else:
        parts = [f"ran {s['ran']}/{s['n']}"]
        if s["checks"]:
            parts.append(f"pass {s['passes']}/{s['checks']}")
    if s["score"] is not None:
        parts.append(f"{s['score']:g}/10" if s["n"] == 1 else f"{s['score']:.1f}/10")
    if s["cost"]:
        parts.append(f"${s['cost']:.2f}" + ("/run" if s["n"] > 1 else ""))
    return " · ".join(parts)


def regressed(base, cand, max_drop, max_pass_drop):
    """Candidate is worse: check pass rate fell more than max_pass_drop, or mean judge score fell more than max_drop."""
    if base["pass"] is not None and cand["pass"] is not None and base["pass"] - cand["pass"] > max_pass_drop:
        return True
    return base["score"] is not None and cand["score"] is not None and base["score"] - cand["score"] > max_drop


def cmd_report(a):
    grid, labels = {}, []
    for p in a.runs:
        r = json.loads(Path(p).read_text())
        grid.setdefault(Path(r["case"]).stem, {}).setdefault(r["label"], []).append(r)
        if r["label"] not in labels:
            labels.append(r["label"])
    if a.baseline and a.baseline in labels:
        labels.remove(a.baseline)
        labels.insert(0, a.baseline)
    lines = ["| case | " + " | ".join(labels) + " |", "|---" * (len(labels) + 1) + "|"]
    bad, totals = [], {lb: [] for lb in labels}
    for case, row in sorted(grid.items()):
        sums = {lb: summary(rs) for lb, rs in row.items()}
        cells = []
        for lb in labels:
            s = sums.get(lb)
            if not s:
                cells.append("-")
                continue
            totals[lb].extend(row[lb])
            txt = cell(s)
            if s["ran"] < s["n"]:
                txt += " ⚠ did not run"
                bad.append(f"{case} ({lb}) did not run")
            elif a.baseline and lb != a.baseline and a.baseline in sums and \
                    regressed(sums[a.baseline], s, a.max_score_drop, a.max_pass_drop):
                txt += " ⚠ regression"
                bad.append(f"{case} ({lb})")
            cells.append(txt)
        lines.append(f"| {case} | " + " | ".join(cells) + " |")
    if len(grid) > 1:
        lines.append("| **all cases** | " + " | ".join(cell(summary(totals[lb])) for lb in labels) + " |")
    if a.baseline:
        lines.append("")
        lines.append(f"**{len(bad)} problem(s) vs `{a.baseline}`**" + (": " + ", ".join(bad) if bad else ""))
    elif bad:
        lines.append(f"\n**{len(bad)} run(s) did not run**: " + ", ".join(bad))
    print("\n".join(lines))
    return 1 if bad else 0


def cmd_list(a):
    files = sorted(Path(a.root).expanduser().glob("*/*.jsonl"), key=lambda f: f.stat().st_mtime, reverse=True)
    for f in files[:a.limit]:
        try:
            info = first_prompt(f)
        except SystemExit:
            continue
        prompt = " ".join(info["prompt"].split())[:90]
        print(f"{(info['timestamp'] or '')[:16]}  {f}\n    cwd: {info['cwd']}\n    {prompt}")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="agentreg", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(required=True)
    r = sub.add_parser("record", help="session JSONL -> case")
    r.add_argument("session")
    r.add_argument("--repo", help="git repo (default: session cwd)")
    r.add_argument("--check", help="shell command that passes when the task is done, e.g. 'pytest -q'")
    r.add_argument("-o", "--out")
    r.set_defaults(fn=cmd_record)
    p = sub.add_parser("replay", help="rerun case in a fresh worktree")
    p.add_argument("case")
    p.add_argument("--agent", choices=AGENT_CALLS, default="claude", help="coding agent CLI to run")
    p.add_argument("--model")
    p.add_argument("--repo", help="override the case's repo path (e.g. in CI)")
    p.add_argument("--label", help="name of this variant in reports (default: model)")
    p.add_argument("--setup", help="shell command run in the worktree before the agent, e.g. 'cp ~/new/CLAUDE.md .'")
    p.add_argument("--permission-mode", default="acceptEdits",
                   help="claude only; acceptEdits lets it edit files but not run shell commands")
    p.add_argument("--runs", type=int, default=1, help="repeat N times (agents are nondeterministic); files get -r1..-rN")
    p.add_argument("--sandbox", action="store_true",
                   help="claude: run shell inside Claude Code's sandbox. codex always has shell in its workspace-write sandbox")
    p.add_argument("--no-guard", action="store_true",
                   help="claude: drop the replay guard hook that blocks cloud CLIs, remote DBs, deploys, MCP tools")
    p.add_argument("--timeout", type=int, default=900)
    p.add_argument("-o", "--out")
    p.set_defaults(fn=cmd_replay)
    j = sub.add_parser("judge", help="score one run or compare two")
    j.add_argument("runs", nargs="+")
    j.add_argument("--judge", choices=AGENT_CALLS, default="claude", help="CLI that runs the judge")
    j.add_argument("--model", help="judge model")
    j.set_defaults(fn=cmd_judge)
    rg = sub.add_parser("regrade", help="re-run the check on saved diffs (after fixing a check); clears verdicts")
    rg.add_argument("runs", nargs="+")
    rg.add_argument("--repo", help="override the case's repo path")
    rg.add_argument("--timeout", type=int, default=900)
    rg.set_defaults(fn=cmd_regrade)
    rp = sub.add_parser("report", help="markdown table of runs; exits 1 on regression vs --baseline")
    rp.add_argument("runs", nargs="+")
    rp.add_argument("--baseline", help="label to compare the others against")
    rp.add_argument("--max-score-drop", type=float, default=2, help="mean judge score drop that counts as regression")
    rp.add_argument("--max-pass-drop", type=float, default=0.34,
                    help="check pass-rate drop that counts as regression (0.34: with 3 runs, 3/3 to 2/3 is noise, 3/3 to 1/3 is not)")
    rp.set_defaults(fn=cmd_report)
    g = sub.add_parser("guard", help=argparse.SUPPRESS)  # PreToolUse hook used by replay
    g.add_argument("--log", required=True)
    g.set_defaults(fn=cmd_guard)

    ls = sub.add_parser("list", help="recent Claude Code sessions with their first prompt")
    ls.add_argument("--root", default="~/.claude/projects")
    ls.add_argument("--limit", type=int, default=20)
    ls.set_defaults(fn=cmd_list)
    a = ap.parse_args(argv)
    if a.fn is cmd_judge and len(a.runs) > 2:
        ap.error("judge takes one or two runs")
    return a.fn(a) or 0


if __name__ == "__main__":
    sys.exit(main())
