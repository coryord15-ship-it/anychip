# amd/gfx1010

Identity for this chip folder. chip-id is a hardware ID, never a marketing name.

- Vendor: `amd`
- chip-id: `gfx1010`
- Adapter name (not the chip-id): `AMD Radeon RX 5700 XT`
- Arch: `gfx1010`
- PCI: `0000:04:00.0`
- PCI vendor:device: `1002:731f`
- Owner unit id: `pci:0000:04:00.0:1002:731f`
- Legacy profile path: `profiles/gfx1010.json`

## How identified

gfx target gfx1010 from ROCm/rocminfo; PCI 1002:731f from ids/known-devices.json; inventory unit pci:0000:04:00.0

Provenance: committed profiles, `upstream.lock.json`, `ids/known-devices.json`,
and inventory PCI addresses from the owner-rig fixture.
