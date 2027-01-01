#!/usr/bin/env python3
"""GitHub Action helper: treat an issue bundle as DATA only.

Never execute or import contributor code. Never check out a contributor
branch. Parse JSON, verify, derive chips/ path, open a review PR.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from chip_layout.submission import (  # noqa: E402
    MAX_BUNDLE_BYTES,
    BundleError,
    derive_record_path,
    parse_bundle_bytes,
    verify_submission_bundle,
)
from chip_layout.validate import validate_tree  # noqa: E402

FENCE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)


def extract_bundle(body: str) -> dict:
    if body is None:
        raise BundleError("issue body is empty")
    raw = body.encode("utf-8")
    if len(raw) > MAX_BUNDLE_BYTES * 2:
        raise BundleError("issue body too large")
    match = FENCE.search(body)
    text = match.group(1) if match else body.strip()
    return parse_bundle_bytes(text.encode("utf-8"))


def gh(*args):
    subprocess.check_call(["gh", *args])


def comment(issue, text):
    subprocess.check_call(
        ["gh", "issue", "comment", str(issue), "--body", text])


def main():
    issue = os.environ.get("ISSUE_NUMBER")
    body = os.environ.get("ISSUE_BODY") or ""
    try:
        bundle = extract_bundle(body)
        verdict = verify_submission_bundle(bundle, require_signature=True)
        if not verdict.get("ok"):
            comment(issue, "Submission validation failed:\n\n- " +
                    "\n- ".join(verdict.get("problems") or ["unknown"]))
            return 1
        derived = verdict["derived"] or derive_record_path(bundle)
        dest = ROOT / derived["path"]
        dest.mkdir(parents=True, exist_ok=True)
        records = bundle.get("records") or []
        out = dest / f"submission-issue-{issue}.json"
        out.write_text(json.dumps({
            "id": f"submission-issue-{issue}",
            "legacy": False,
            "chip_id": derived["chip_id"],
            "unit_id": derived["unit_id"],
            "records": records,
            "source_issue": int(issue),
            "settings_id": (records[0] or {}).get("settings_id") if records else None,
        }, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        tree = validate_tree(chip=derived["chip_id"])
        # New records may fail required fields; report those, do not merge.
        branch = f"data/{derived['chip_id']}/submission-{issue}"
        subprocess.check_call(["git", "checkout", "-b", branch])
        subprocess.check_call(["git", "add", str(out.relative_to(ROOT))])
        subprocess.check_call([
            "git", "-c", "user.name=anychip-bot",
            "-c", "user.email=anychip-bot@users.noreply.github.com",
            "commit", "-m", f"Add submission records from issue #{issue}",
        ])
        subprocess.check_call(["git", "push", "-u", "origin", branch])
        pr = subprocess.check_output([
            "gh", "pr", "create",
            "--title", f"Submission from issue #{issue} ({derived['chip_id']})",
            "--body", (
                f"Data-only submission from #{issue}.\n\n"
                f"Target: `{derived['path']}`\n\n"
                "Never auto-merged. Owner review required.\n"
                + (("Validation notes:\n- " + "\n- ".join(tree.get("problems") or []))
                   if tree.get("problems") else "Local data-validate passed.")
            ),
            "--base", "main",
            "--head", branch,
        ], text=True)
        comment(issue, f"Opened review PR: {pr.strip()}\n\nTarget path: `{derived['path']}`")
        return 0
    except (BundleError, ValueError, OSError, subprocess.CalledProcessError) as exc:
        try:
            comment(issue, f"Submission rejected: {exc}")
        except Exception:
            print(exc, file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
