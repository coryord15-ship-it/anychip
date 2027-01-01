"""Render DEPENDENCIES.md from the machine-readable manifest."""
from __future__ import annotations

from pathlib import Path

from dependencies.load import load_manifest, repo_root


def render_dependencies_md(manifest=None, *, root=None):
    manifest = manifest or load_manifest(root)
    lines = [
        "# AnyChip dependencies (C6)",
        "",
        "Reproducibility is the product. A stranger's numbers are only",
        "comparable to ours if their library stack matches the one our",
        "records were measured on.",
        "",
        f"**Measured stack:** {manifest.get('measured_stack')}",
        "",
        manifest.get("pin_policy") or "",
        "",
        manifest.get("joe_c6_pass") or "",
        "",
        "Machine-readable source: [`dependencies/manifest.json`](dependencies/manifest.json).",
        "This file is generated from that manifest. Keep them in sync with",
        "`anychip deps docs --write`.",
        "",
        "## Commands",
        "",
        "```bash",
        "anychip deps check",
        "anychip deps check --json",
        "anychip deps check --lane latest",
        "anychip deps check --lane pinned --container --strict",
        "anychip deps install --dry-run",
        "anychip deps install --live    # explicit; still does not float pins",
        "```",
        "",
        "The check runs before any install. Install covers gaps only.",
        "Dry-run is the default. No sudo or network without `--live`.",
        "",
        "Include `anychip deps check --json` output with submissions so",
        "results stay comparable.",
        "",
        "## Entries (run order)",
        "",
        "## Two lanes",
        "",
        "The **pinned** lane is the exact stack the records were measured on.",
        "The **latest** lane tracks the newest upstream release or nightly",
        "beside that pin. Records always state which lane and snapshot they",
        "ran on (`deps_lane`, `deps_snapshot`).",
        "",
        "A pin bump happens only via a PR that cites a record measured on",
        "the newer version. The watcher may bump only the latest lane.",
        "",
        "| Order | Id | Role | Pinned | Latest | Upstream |",
        "|---|---|---|---|---|---|",
    ]
    for entry in manifest.get("entries") or []:
        version = entry.get("version") or "UNPINNED / needs-evidence"
        latest = entry.get("latest_version") or "needs-watch"
        lines.append(
            f"| {entry.get('run_order')} | `{entry.get('id')}` | "
            f"{entry.get('role')} | {version} | "
            f"{latest} | {entry.get('upstream')} |"
        )
    lines.append("")
    for entry in manifest.get("entries") or []:
        lines.append(f"### {entry.get('name')} (`{entry.get('id')}`)")
        lines.append("")
        lines.append(f"- Upstream: {entry.get('upstream')}")
        pin = entry.get("version") or "UNPINNED / needs-evidence"
        lines.append(f"- Pinned lane: {pin} ({entry.get('pin_status')})")
        latest = entry.get("latest_version") or "needs-watch"
        lines.append(
            f"- Latest lane: {latest} ({entry.get('latest_status')})"
        )
        if entry.get("version_note"):
            lines.append(f"- Note: {entry.get('version_note')}")
        lines.append("- Evidence:")
        for ev in entry.get("evidence") or []:
            lines.append(f"  - `{ev.get('path')}` — {ev.get('cite')}")
        lines.append("- Install:")
        for step in (entry.get("install") or {}).get("steps") or []:
            lines.append(f"  - {step}")
        lines.append("")
    lines.append("## Pin corrections")
    lines.append("")
    lines.append(
        "A wrong pin is fixed by a pull request that cites a rig record "
        "measured on the newer version. Preference, latest-upstream, or "
        "an uncited version is not evidence. The latest-lane watcher never "
        "edits the pinned lane."
    )
    lines.append("")
    lines.append("## Container images")
    lines.append("")
    lines.append(
        "A machine needs the GPU driver plus one image pull. Dockerfiles "
        "in `containers/` are generated from this manifest:"
    )
    lines.append("")
    lines.append("- `containers/Dockerfile.pinned` — measured ROCm 7.2.4 stack")
    lines.append("- `containers/Dockerfile.latest` — latest-lane snapshot")
    lines.append("")
    lines.append(
        "Images publish to GHCR as "
        "`ghcr.io/<repo>:rocm<version>-YYYY-MM-DD` plus a rolling "
        "`pinned` or `latest` tag. Each image embeds "
        "`/opt/anychip/image-manifest.json`. Host-provided driver and "
        "deferred source builds are labelled, not silently skipped. "
        "The image workflow is not a required check."
    )
    lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def write_dependencies_md(*, root=None):
    root = Path(root) if root else repo_root()
    text = render_dependencies_md(root=root)
    path = root / "DEPENDENCIES.md"
    path.write_text(text, encoding="utf-8")
    return path
