"""Turn a finished run into local suggestion entries. Does not post."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path


def _load(path):
    path = Path(path)
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def suggestions_from_run(run_dir):
    run_dir = Path(run_dir)
    todo = _load(run_dir / "emulation-todo.json") or {}
    executor = _load(run_dir / "executor-todo.json") or {}
    date = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    lines = [
        "# Suggestions from run",
        "",
        "Generated locally from a finished run. Nothing was posted.",
        "",
        "## Open proposals",
        "",
    ]
    entries = 0
    for item in todo.get("formats") or []:
        fmt = item.get("format")
        lines.extend(_entry(
            f"Emulate {fmt}",
            date,
            f"Add or verify a codec and emulated GEMM for {fmt}.",
            f"format {fmt}",
            item.get("reason") or "no native path and no verified emulation yet",
            str(run_dir / "emulation-todo.json"),
        ))
        entries += 1
    if executor.get("n_questions"):
        lines.extend(_entry(
            "Build missing question executors",
            date,
            f"{executor.get('n_questions')} questions have no executor.",
            "question tag",
            json.dumps(executor.get("counts_by_tag") or {}, sort_keys=True),
            str(run_dir / "executor-todo.json"),
        ))
        entries += 1
    if entries == 0:
        lines.append("_None yet._")
        lines.append("")
    lines.extend(["## Accepted", "", "_None yet._", "", "## Declined", "", "_None yet._", ""])
    path = run_dir / "SUGGESTIONS.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def _entry(title, date, what, axes, why, evidence):
    return [
        f"### {title}",
        "",
        f"- **Title:** {title}",
        "- **Proposer:** anychip suggest",
        f"- **Date:** {date}",
        f"- **What to probe/build/emulate:** {what}",
        f"- **Matrix axes:** {axes}",
        f"- **Why it's valuable:** {why}",
        "- **Which phase it fits:** new",
        f"- **Evidence/links:** {evidence}",
        "",
    ]


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(prog="anychip suggest")
    parser.add_argument("--from-run", required=True)
    args = parser.parse_args(argv)
    path = suggestions_from_run(args.from_run)
    print(path)
    return 0
