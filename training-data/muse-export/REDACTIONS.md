# Redactions and drops: training-data batch 2 (Muse export)

Source: `/workspace/muse-export/new-engineering/` (509 files). Nothing was executed. No secret values are written in this file.

## Summary

- Files kept: 245. Files excluded: 261. Duplicates of batch 1 dropped: 0. Duplicates inside the batch dropped: 3.
- Files changed by sanitizing: 17.
- Windows home paths (drive-letter form, the /mnt/win-c and /mnt/q1-win mount forms, and one bare drive-relative form) replaced with `~`: 25 occurrences. Two paths that were already written with a user placeholder instead of a name were also replaced with `~`.
- Linux home paths (the Linux home folder of the owner account, two spellings of the user name, including the installer target copy) replaced with `~`: 25 occurrences.
- Linux hostname (owner name plus the motherboard model) replaced with `<hostname>`: 6 occurrences.
- Linux login name in the autoinstall file (username line and a chown line) replaced with `<user>`: 2 occurrences.
- Tailscale / 100.x addresses: 0 found. Email addresses: 0 found. The GitHub account name appears only as a public repo path and was left as is.
- Family names (the two family members named in the brief), street address, phone numbers, API keys/tokens, Wi-Fi names or passwords: none found in the kept files.

## Secrets scan

No credentials found in the kept files. The only key-prefix pattern hit in the source set was inside the word "task-" (`task-fizzbuzz_list.py` in a MoE log excerpt). No .env, key or token files. The autoinstall `password: "!"` is a disabled-password marker, not a password.

## Excluded (not copied)

- Game/3D character pipeline (repro-supervisor): 87 files
- Game cards (SYOPHYTE inventions): 64 files
- Reports/letters to people: 27 files
- Game-engine source (SYOPHYTE): 25 files
- PC worker / game-asset pipeline: 22 files
- Hearth CRM app: 15 files
- 3D models: 5 files
- Chat excerpts: 5 files
- Non-compute: Blender scene package: 4 files
- Compiled bytecode: 2 files
- LoRA training logs: 2 files
- Non-compute: agent tooling notes: 1 files
- Non-compute: storyboard: 1 files
- Personal system dump: 1 files

The full list is in INVENTORY.md.

## Author credit

`muse-export/rx-5700-xt-rocm/github-package/LICENSE.txt`: MIT copyright line with the owner's full name, kept as the author credit.

## Per-file changes

| file | changes |
| --- | --- |
| `muse-export/bob-reports-and-upstream-filings/LM-FA-BUG-FILING-FILLED-20261129.md` | windows-home-placeholder: 1 |
| `muse-export/moe-expert-placement/DEPTH-AND-TENSORS-RESULTS.md` | windows-home: 1 |
| `muse-export/moe-expert-placement/EXTENSION-E2-RESULTS.md` | windows-home: 1 |
| `muse-export/moe-expert-placement/EXTENSION-E5-STACKED-RECIPE-RESULTS.md` | windows-home: 1 |
| `muse-export/moe-expert-placement/LM-FA-ALL-MODELS-20261129.md` | windows-home: 2 |
| `muse-export/moe-expert-placement/LM-FA-BUG-REPORT-FILED-20261129.md` | windows-home-placeholder: 1 |
| `muse-export/moe-expert-placement/LM-FA-FIX-APPLIED-20261129.md` | windows-home: 1 |
| `muse-export/moe-expert-placement/MOE-STEP2-REPORT.md` | windows-home: 2 |
| `muse-export/moe-expert-placement/N8-LMS-RUNTIME-FAIR-FIGHT-RESULTS-20261129.md` | windows-home: 1 |
| `muse-export/moe-expert-placement/Q3-FULLGPU-RESULTS.md` | windows-home: 1 |
| `muse-export/moe-expert-placement/ROCBLASLT-FALLBACK-RESULTS.md` | windows-home: 1 |
| `muse-export/moe-expert-placement/T1-T4-IGPU-BATCH-RESULTS-20261129.md` | windows-home: 1 |
| `muse-export/moe-expert-placement/T5-IGPU-OFF-RERUN-RESULTS-20261129.md` | windows-home: 1 |
| `muse-export/moe-expert-placement/VULKAN-VS-ROCM-MATCHED-RESULTS.md` | windows-home: 3 |
| `muse-export/pc-worker-and-user-uploads/optimization-program-cleaned_15_f2be.md` | linux-home: 6 |
| `muse-export/rx-5700-xt-rocm/5700XT-Test-Record.md` | hostname: 6, linux-home: 17, windows-home: 7 |
| `muse-export/rx-5700-xt-rocm/linux-boot-kit/autoinstall/user-data.txt` | linux-home: 2, linux-username: 2 |

## Post-pass (parent, Jan 1 2027 9:55 PM ET)
- Removed local-model-exams/ (152 files): coding tasks built around the owner's private game engine, which is not to be published before licensing.
- Replaced the private game-engine names with <game-engine> in the files listed above.

## File names stored in the repository

Four files arrived with no suffix. The training-data guard allows only text, code, and ledger suffixes, so they are stored as:

- `rx-5700-xt-rocm/github-package/VERSION.txt`
- `rx-5700-xt-rocm/github-package/LICENSE.txt`
- `rx-5700-xt-rocm/linux-boot-kit/autoinstall/meta-data.txt`
- `rx-5700-xt-rocm/linux-boot-kit/autoinstall/user-data.txt`

The file contents were not changed by the rename.
