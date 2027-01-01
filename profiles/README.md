# profiles/ (legacy)

Device profiles moved to `chips/<vendor>/<chip-id>/profile.json`.

| Old path | New path |
|---|---|
| `profiles/gfx1201.json` | `chips/amd/gfx1201/profile.json` |
| `profiles/gfx1010.json` | `chips/amd/gfx1010/profile.json` |
| `profiles/gfx1036.json` | `chips/amd/gfx1036/profile.json` |
| `profiles/cpu.json` | `chips/amd/cpu-package-0/profile.json` |
| `profiles/cpu+igpu9900.json` | `chips/amd/cpu-igpu-9900/profile.json` |

Loaders shim the old paths to the new files. Opening a missing old
path raises an error that names the new location.

`candidates.json` stays here: it is a cross-chip candidate log, not a
per-chip profile.

See [`LEARNING.md`](../LEARNING.md) and [`chips/LAYOUT.json`](../chips/LAYOUT.json).
