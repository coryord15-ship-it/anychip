# Inventory fixtures

These files are **FIXTURE DATA**. They are not measurements.

PCI addresses, HIP indexes, and DRM nodes match the Phase 10
attribution fixtures where those fixtures already named a card.
PCI device IDs are fixture-labelled (`fixture:…`); they are not
claimed as real silicon IDs.

The owner-rig iGPU arch `gfx1036` is the in-repo profile name
(`profiles/gfx1036.json`), labelled here as fixture data.

`unknown-gpu.json` is a synthetic card with an unknown PCI device
ID and gfx target `gfx13xx`. It must keep a stable ID, classify
from hardware facts, and carry family `unknown family`.

Owner-rig RX 9070 XT topology `4 x 2 x 8 = 64` is driver-reported
FIXTURE DATA, never inferred from the marketing name.
