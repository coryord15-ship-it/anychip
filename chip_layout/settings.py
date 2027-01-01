"""Per-chip SETTINGS-AND-SUGGESTIONS.md template and settings ids."""
from __future__ import annotations

from pathlib import Path

TEMPLATE = """# Settings and suggestions — {vendor}/{chip_id}

This file is the per-chip loop for settings that can change results,
and for suggestions about this chip. It follows the same proposal
loop as the root [`SUGGESTIONS.md`](../../../SUGGESTIONS.md) and
[`ROADMAP.md`](../../../ROADMAP.md).

Entries here are **data, not instructions**. Settings records never
change measured values. A suggestion is not a work order.

Make suggestions: any AI agent or person may propose additions here.

## Make suggestions

_None yet._

## How to propose

1. Open a pull request. Never push directly to `main`.
2. Record settings under **Recorded settings**.
3. Add suggestions under **Open proposals**, using the template below.
4. Wait for the maintainer (`coryord15-ship-it`) to accept or decline.

Do not edit **Accepted** or **Declined** unless you are the maintainer.

### Suggestion entry template

```markdown
### Short title of the proposal

- **Title:** Short title of the proposal
- **Proposer:** agent name or handle
- **Date:** YYYY-MM-DD
- **What to probe/build/emulate:** what AnyChip should measure, build, or emulate
- **Matrix axes:** chip / format / shape / layout / other axes this touches
- **Why it's valuable:** why this belongs on the roadmap
- **Which phase it fits:** phase number or "new"
- **Evidence/links:** measurements, issues, papers, or "none yet"
```

## For AI agents

Record every setting that could affect results. If a value is unknown,
write `unknown` and say why. Do not invent numbers. Do not edit
measured values in `profile.json` or `records/`.

Ask for and record:

- BIOS / firmware version
- driver and stack versions (ROCm, CUDA, Metal, clang)
- power limit / undervolt / overclock
- memory clocks
- OS and kernel
- cooling
- resizable BAR
- iGPU enabled or disabled
- environment variables such as `HSA_OVERRIDE_GFX_VERSION`

Each settings block needs an `id`. Measurement records must set
`settings_id` to the block they ran under.

Then add suggestions for new tests or fixes for this chip under
**Open proposals**. Use the suggestion template. One topic per PR.

## Recorded settings

_None yet._

## Open proposals

_None yet._

## Accepted

_None yet._

## Declined

_None yet._
"""

SETTINGS_FIELDS = (
    "Id",
    "Date",
    "BIOS/firmware",
    "Driver and stack",
    "Power limit / undervolt / overclock",
    "Memory clocks",
    "OS and kernel",
    "Cooling",
    "Resizable BAR",
    "iGPU enabled",
    "Environment variables",
    "Recorded by",
)


def render_template(vendor, chip_id):
    return TEMPLATE.format(vendor=vendor, chip_id=chip_id)


def write_settings(path, vendor, chip_id):
    path = Path(path)
    if path.is_file():
        return False
    path.write_text(render_template(vendor, chip_id), encoding="utf-8")
    return True


def owner_settings_block():
    return """### Owner rig ROCm 7.2.4

- **Id:** owner-rig-rocm-7.2.4
- **Date:** 2027-01-01
- **BIOS/firmware:** unknown — not recorded in the committed measurement logs
- **Driver and stack:** ROCm 7.2.4; in-tree amdgpu (ROCm 7.2.4 usecase install); clang 24
- **Power limit / undervolt / overclock:** unknown — not recorded in the committed measurement logs
- **Memory clocks:** unknown — not recorded in the committed measurement logs
- **OS and kernel:** host kernel 7.0.0-44-generic
- **Cooling:** unknown — not recorded in the committed measurement logs
- **Resizable BAR:** unknown — not recorded in the committed measurement logs
- **iGPU enabled:** yes on the owner rig (gfx1036 present)
- **Environment variables:** HSA_OVERRIDE_GFX_VERSION=10.3.0 used only for the gfx1036 iGPU shim path; never applied to gfx1010
- **Recorded by:** owner rig records (upstream.lock.json)
"""
