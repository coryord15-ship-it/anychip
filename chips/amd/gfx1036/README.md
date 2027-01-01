# amd/gfx1036

Identity for this chip folder. chip-id is a hardware ID, never a marketing name.

- Vendor: `amd`
- chip-id: `gfx1036`
- Adapter name (not the chip-id): `AMD Radeon Graphics (9900X3D iGPU)`
- Arch: `gfx1036`
- PCI: `0000:0c:00.0`
- PCI vendor:device: `unknown in committed known-devices.json`
- Owner unit id: `pci:0000:0c:00.0`
- Legacy profile path: `profiles/gfx1036.json`

## How identified

gfx target gfx1036 from the in-repo iGPU profile; inventory PCI 0000:0c:00.0; chip-id is the gfx target, not the marketing name

Provenance: committed profiles, `upstream.lock.json`, `ids/known-devices.json`,
and inventory PCI addresses from the owner-rig fixture.
