"""Watch upstream releases and bump only the latest lane.

Never edits pinned versions. Dry-run by default. A live PR/issue is
opened only with an explicit flag, and only when no matching open
PR or issue already exists.
"""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from copy import deepcopy
from pathlib import Path

from dependencies.load import load_manifest, repo_root

WATCH_TITLE = "C6 latest-lane bump"
WATCH_LABEL = "c6-latest-lane"


def _get_json(url, *, token=None):
    headers = {
        "User-Agent": "anychip-c6-watch",
        "Accept": "application/vnd.github+json",
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def latest_upstream(entry, *, fixture=None):
    if fixture is not None:
        row = (fixture.get("upstream") or {}).get(entry["id"]) or {}
        return {
            "id": entry["id"],
            "version": row.get("version"),
            "source": row.get("source") or "fixture",
            "ok": bool(row.get("version")),
        }
    watch = entry.get("watch") or {}
    kind = watch.get("kind")
    try:
        if kind == "github_release":
            data = _get_json(
                f"https://api.github.com/repos/{watch['repo']}/releases/latest")
            tag = data.get("tag_name")
            return {
                "id": entry["id"],
                "version": tag,
                "source": data.get("html_url"),
                "ok": bool(tag),
            }
        if kind == "github_tag":
            data = _get_json(
                f"https://api.github.com/repos/{watch['repo']}/tags?per_page=1")
            tag = (data[0] or {}).get("name") if data else None
            return {
                "id": entry["id"],
                "version": tag,
                "source": f"https://github.com/{watch['repo']}/tags",
                "ok": bool(tag),
            }
        if kind == "gitlab_release":
            project = urllib.request.quote(watch["project"], safe="")
            data = _get_json(
                f"https://gitlab.freedesktop.org/api/v4/projects/{project}/releases?per_page=1")
            tag = (data[0] or {}).get("tag_name") if data else None
            return {
                "id": entry["id"],
                "version": tag,
                "source": f"https://gitlab.freedesktop.org/{watch['project']}/-/releases",
                "ok": bool(tag),
            }
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, KeyError) as exc:
        return {
            "id": entry["id"],
            "version": None,
            "source": str(exc),
            "ok": False,
        }
    return {"id": entry["id"], "version": None, "source": "no watcher", "ok": False}


def plan_latest_bumps(manifest, observations):
    bumps = []
    by_id = {row["id"]: row for row in observations}
    for entry in manifest.get("entries") or []:
        obs = by_id.get(entry["id"]) or {}
        new = obs.get("version")
        if not new:
            continue
        if entry.get("latest_version") == new and entry.get("latest_status") == "tracked":
            continue
        bumps.append({
            "id": entry["id"],
            "from": entry.get("latest_version"),
            "to": new,
            "source": obs.get("source"),
            "pinned_untouched": entry.get("version"),
        })
    return bumps


def apply_latest_bumps(manifest, bumps, *, checked):
    updated = deepcopy(manifest)
    by_id = {b["id"]: b for b in bumps}
    for entry in updated.get("entries") or []:
        bump = by_id.get(entry["id"])
        if not bump:
            continue
        # Latest lane only.
        entry["latest_version"] = bump["to"]
        entry["latest_status"] = "tracked"
        entry["latest_source"] = bump.get("source")
        entry["latest_checked"] = checked
    if bumps:
        lanes = updated.setdefault("lanes", {}).setdefault("latest", {})
        lanes["snapshot_date"] = checked
    return updated


def existing_open_watch(repo, *, token=None, fixture=None):
    if fixture is not None:
        return list(fixture.get("open") or [])
    if not repo:
        return []
    found = []
    try:
        pulls = _get_json(
            f"https://api.github.com/repos/{repo}/pulls?state=open&per_page=50",
            token=token)
        for pr in pulls:
            title = pr.get("title") or ""
            if WATCH_TITLE in title:
                found.append({"kind": "pr", "number": pr.get("number"), "title": title})
        issues = _get_json(
            f"https://api.github.com/repos/{repo}/issues?state=open&per_page=50",
            token=token)
        for issue in issues:
            title = issue.get("title") or ""
            if WATCH_TITLE in title and "pull_request" not in issue:
                found.append({
                    "kind": "issue",
                    "number": issue.get("number"),
                    "title": title,
                })
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError):
        return found
    return found


def watch_latest(*, root=None, fixture=None, live=False, repo=None, token=None,
                 checked="2027-01-01"):
    root = Path(root) if root else repo_root()
    manifest = load_manifest(root)
    observations = [
        latest_upstream(entry, fixture=fixture)
        for entry in manifest.get("entries") or []
    ]
    bumps = plan_latest_bumps(manifest, observations)
    existing = existing_open_watch(
        repo or os.environ.get("GITHUB_REPOSITORY"),
        token=token or os.environ.get("GITHUB_TOKEN"),
        fixture=fixture,
    )
    result = {
        "schema": "anychip.deps.watch.v1",
        "dry_run": not live,
        "bumps": bumps,
        "observations": observations,
        "existing_open": existing,
        "pinned_lane_touched": False,
        "action": "none",
    }
    if not bumps:
        result["action"] = "up-to-date"
        return result
    if existing:
        result["action"] = "skip-duplicate"
        return result
    if not live:
        result["action"] = "would-open-pr"
        result["proposed_manifest"] = apply_latest_bumps(
            manifest, bumps, checked=checked)
        return result
    result["action"] = "live-not-executed-here"
    result["note"] = (
        "The scheduled workflow opens the PR. This function never edits "
        "the pinned lane."
    )
    result["proposed_manifest"] = apply_latest_bumps(
        manifest, bumps, checked=checked)
    return result
