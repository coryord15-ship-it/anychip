"""Community path: owners run the battery and submit signed Phase 10 bundles.

Nothing is posted upstream. Fixture submissions stay labelled FIXTURE DATA.
"""
from __future__ import annotations

from ai_boxes.families import BOXES, FAMILIES

COMMUNITY_STEPS = (
    "Run the Phase 11 battery on the owner's box (live commands in LIVE.md).",
    "Keep every unmeasured row UNVERIFIED. Do not paste fixture numbers.",
    "Export a signed bundle with Phase 10: anychip export --sign.",
    "Verify locally: anychip verify <bundle>.",
    "Submit the signed JSON through the matrix-repo-template path.",
    "Cory's Strix Halo becomes the first in-house box once bought.",
)


def community_plan():
    return {
        "title": "Phase 11 community path",
        "boxes": list(BOXES),
        "families": list(FAMILIES),
        "signing": "Phase 10 Ed25519 (`trust/SIGNING.md`)",
        "schema": "submissions/schema.json",
        "matrix_template": "matrix-repo-template/",
        "steps": list(COMMUNITY_STEPS),
        "commands": [
            "python3 -m ai_boxes live --family all --box strix-halo --out probes/records",
            "anychip export --sign --device gfx1151 --sku strix-halo --out submissions/strix-halo.json",
            "anychip verify submissions/strix-halo.json",
            "python3 matrix-repo-template/build_matrix.py --fixtures --out /tmp/matrix-site",
        ],
        "in_house_note": (
            "Cory's Strix Halo becomes the first in-house box once bought. "
            "Until that live run, in-house rows stay UNVERIFIED."
        ),
        "upstream": "Post nothing upstream.",
        "verification": "UNVERIFIED",
    }


def render_markdown(plan=None):
    plan = plan or community_plan()
    lines = [
        f"# {plan['title']}",
        "",
        plan.get("in_house_note") or "",
        "",
        "Owners run the battery and submit signed results through the "
        "Phase 10 signing path and the public matrix template.",
        "",
    ]
    for i, step in enumerate(plan.get("steps") or [], 1):
        lines.append(f"{i}. {step}")
    lines.append("")
    lines.append("```bash")
    for cmd in plan.get("commands") or []:
        lines.append(cmd)
    lines.append("```")
    lines.append("")
    lines.append("Nothing is posted upstream.")
    lines.append("")
    return "\n".join(lines)
