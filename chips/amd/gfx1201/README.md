# amd/gfx1201

Identity for this chip folder. chip-id is a hardware ID, never a marketing name.

- Vendor: `amd`
- chip-id: `gfx1201`
- Adapter name (not the chip-id): `AMD Radeon RX 9070 XT`
- Arch: `gfx1201`
- PCI: `0000:03:00.0`
- PCI vendor:device: `1002:744c`
- Owner unit id: `pci:0000:03:00.0:1002:744c`
- Legacy profile path: `profiles/gfx1201.json`

## How identified

gfx target gfx1201 from ROCm/rocminfo; PCI 1002:744c from ids/known-devices.json; inventory unit pci:0000:03:00.0

Provenance: committed profiles, `upstream.lock.json`, `ids/known-devices.json`,
and inventory PCI addresses from the owner-rig fixture.
