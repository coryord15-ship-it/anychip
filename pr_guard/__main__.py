"""python -m pr_guard --base SHA --head SHA --out verdict.json"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from pr_guard.collect import collect_changes, load_event
from pr_guard.engine import evaluate_changes, load_rules, render_summary


def _schema_problems(root, base):
    problems = []
    try:
        proc = subprocess.run(
            [sys.executable, "-m", "chip_layout.validate", "--base", base],
            cwd=str(root), capture_output=True, text=True)
    except OSError as exc:
        return [f"schema validator failed to start: {exc}"]
    if proc.returncode != 0:
        text = (proc.stdout or "") + "\n" + (proc.stderr or "")
        for line in text.splitlines():
            line = line.strip()
            if line:
                problems.append(line)
        if not problems:
            problems.append("chip schema validation failed")
    return problems


def main(argv=None):
    parser = argparse.ArgumentParser(description="AnyChip PR guard")
    parser.add_argument("--root", default=".")
    parser.add_argument("--base", required=True)
    parser.add_argument("--head", required=True)
    parser.add_argument("--out", default="pr-guard-verdict.json")
    parser.add_argument("--summary", default=os.environ.get("GITHUB_STEP_SUMMARY"))
    parser.add_argument("--event", default=os.environ.get("GITHUB_EVENT_PATH"))
    parser.add_argument("--skip-schema", action="store_true")
    args = parser.parse_args(argv)
    root = Path(args.root)
    changes, commits = collect_changes(root, args.base, args.head)
    title, body = load_event(args.event)
    schema = [] if args.skip_schema else _schema_problems(root, args.base)
    # Schema validation reads the working tree. CI checks out PR data
    # and runs the trusted validator from the base branch.
    verdict = evaluate_changes(
        changes, rules=load_rules(), title=title, body=body,
        commits=commits, schema_problems=schema)
    Path(args.out).write_text(
        json.dumps(verdict, indent=2) + "\n", encoding="utf-8")
    summary = render_summary(verdict)
    sys.stdout.write(summary)
    if args.summary:
        with open(args.summary, "a", encoding="utf-8") as fh:
            fh.write(summary)
    return 0 if verdict["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
