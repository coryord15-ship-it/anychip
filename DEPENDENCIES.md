# AnyChip dependencies (C6)

Reproducibility is the product. A stranger's numbers are only
comparable to ours if their library stack matches the one our
records were measured on.

**Measured stack:** ROCm 7.2.4

Two lanes. The pinned lane follows cited records only. A pin bump happens only via a PR that cites a record measured on the newer version, never by preference or by floating to latest. Where records do not cite an exact version, the pin stays UNPINNED / needs-evidence for Joe's rig pass. The latest lane tracks newest upstream and is the only lane the watcher may bump.

Joe runs the PC-side C6 pass against this manifest after it lands. One manifest, one owner per side, no duplicate builds.

Machine-readable source: [`dependencies/manifest.json`](dependencies/manifest.json).
This file is generated from that manifest. Keep them in sync with
`anychip deps docs --write`.

## Commands

```bash
anychip deps check
anychip deps check --json
anychip deps check --lane latest
anychip deps check --lane pinned --container --strict
anychip deps install --dry-run
anychip deps install --live    # explicit; still does not float pins
```

The check runs before any install. Install covers gaps only.
Dry-run is the default. No sudo or network without `--live`.

Include `anychip deps check --json` output with submissions so
results stay comparable.

## Entries (run order)

## Two lanes

The **pinned** lane is the exact stack the records were measured on.
The **latest** lane tracks the newest upstream release or nightly
beside that pin. Records always state which lane and snapshot they
ran on (`deps_lane`, `deps_snapshot`).

A pin bump happens only via a PR that cites a record measured on
the newer version. The watcher may bump only the latest lane.

| Order | Id | Role | Pinned | Latest | Upstream |
|---|---|---|---|---|---|
| 1 | `rocm` | base | 7.2.4 | rocm-7.14.0 | https://github.com/ROCm/ROCm |
| 2 | `amdgpu-driver` | base | in-tree amdgpu (ROCm 7.2.4 usecase install) | therock-10.0 | https://github.com/ROCm/ROCK-Kernel-Driver |
| 3 | `clang-hipcc` | base | 24 | therock-10.2 | https://github.com/ROCm/llvm-project |
| 4 | `hipblaslt-stock` | base | 7.2.4 | therock-10.2 | https://github.com/ROCm/rocm-libraries |
| 5 | `rocblas-stock` | base | 7.2.4 | therock-10.2 | https://github.com/ROCm/rocm-libraries |
| 6 | `miopen` | c6 | ships-with-rocm-7.2.4 | rocm-7.2.3 | https://github.com/ROCm/MIOpen |
| 7 | `rocwmma-headers` | base | 7.2.4 | therock-10.2 | https://github.com/ROCm/rocm-libraries |
| 8 | `pytorch-rocm` | base | 2.11.0+rocm7.2 | v2.16.0 | https://github.com/pytorch/pytorch |
| 9 | `vulkan-radv` | base | RADV 25.2.8 / Vulkan 1.4.318 | needs-watch | https://gitlab.freedesktop.org/mesa/mesa |
| 10 | `aiter` | c6 | UNPINNED / needs-evidence | v0.1.34 | https://github.com/ROCm/aiter |
| 11 | `hipblaslt-rocblas-source-pair` | c6 | UNPINNED / needs-evidence | therock-10.2 | https://github.com/ROCm/rocm-libraries |
| 12 | `asan-diagnostic` | c6 | UNPINNED / needs-evidence | therock-10.2 | https://github.com/ROCm/llvm-project |
| 13 | `glslang` | c6 | 15.1.0 | 16.7.0 | https://github.com/KhronosGroup/glslang |
| 14 | `spirv-tools` | c6 | UNPINNED / needs-evidence | v2026.5 | https://github.com/KhronosGroup/SPIRV-Tools |

### ROCm (`rocm`)

- Upstream: https://github.com/ROCm/ROCm
- Pinned lane: 7.2.4 (pinned)
- Latest lane: rocm-7.14.0 (tracked)
- Note: Measured stack. Do not float to 10.x / TheRock.
- Evidence:
  - `upstream.lock.json` — rocm.version 7.2.4, path /opt/rocm-7.2.4
  - `chips/amd/gfx1201/SETTINGS-AND-SUGGESTIONS.md` — Driver and stack: ROCm 7.2.4
  - `chips/amd/gfx1201/findings.json` — measured_on.rocm 7.2.4
- Install:
  - Install the ROCm 7.2.4 usecase stack to /opt/rocm-7.2.4 as recorded in upstream.lock.json.
  - Do not upgrade to a newer ROCm to satisfy this pin.

### amdgpu driver (`amdgpu-driver`)

- Upstream: https://github.com/ROCm/ROCK-Kernel-Driver
- Pinned lane: in-tree amdgpu (ROCm 7.2.4 usecase install) (pinned)
- Latest lane: therock-10.0 (tracked)
- Note: Driver string from the lock and per-chip settings.
- Evidence:
  - `upstream.lock.json` — rocm.driver in-tree amdgpu (ROCm 7.2.4 usecase install)
  - `chips/amd/gfx1201/SETTINGS-AND-SUGGESTIONS.md` — in-tree amdgpu (ROCm 7.2.4 usecase install)
- Install:
  - Use the in-tree amdgpu that shipped with the ROCm 7.2.4 usecase install.
  - Do not swap drivers without a new rig record.

### ROCm clang / hipcc (`clang-hipcc`)

- Upstream: https://github.com/ROCm/llvm-project
- Pinned lane: 24 (pinned)
- Latest lane: therock-10.2 (tracked)
- Note: Findings and settings cite clang 24. Substrate profile boundaries also cite 22.0.0git roc-7.2.4; both strings are recorded, neither is invented. Check accepts either cited string.
- Evidence:
  - `chips/amd/gfx1201/findings.json` — measured_on.clang 24
  - `chips/amd/gfx1201/SETTINGS-AND-SUGGESTIONS.md` — clang 24
  - `upstream.lock.json` — staging-llvm clang 24, commit b67459e7
  - `chips/amd/gfx1201/profile.json` — substrate boundary clang 22.0.0git roc-7.2.4
- Install:
  - hipcc ships with ROCm 7.2.4. Reinstall ROCm 7.2.4 if hipcc is missing.
  - Staging LLVM clang 24 is recorded in upstream.lock.json for source builds.

### stock hipBLASLt (`hipblaslt-stock`)

- Upstream: https://github.com/ROCm/rocm-libraries
- Pinned lane: 7.2.4 (pinned)
- Latest lane: therock-10.2 (tracked)
- Note: Stock library from ROCm 7.2.4. Tables fingerprint d0839b094dcab87dba2c074f51cc0a5d7d755b3fd0babcfa55bbe470ebf676e8.
- Evidence:
  - `upstream.lock.json` — hipblaslt_tables_sha256 d0839b09...; rocm 7.2.4
  - `chips/amd/gfx1201/findings.json` — measured_on.hipblaslt_tables_sha256
- Install:
  - Stock hipBLASLt ships with ROCm 7.2.4. Skip if libhipblaslt.so is present.
  - Compare the Tensile tables fingerprint to upstream.lock.json when the files are readable.

### stock rocBLAS (`rocblas-stock`)

- Upstream: https://github.com/ROCm/rocm-libraries
- Pinned lane: 7.2.4 (pinned)
- Latest lane: therock-10.2 (tracked)
- Note: Stock rocBLAS from ROCm 7.2.4. gfx1010 FP16 Tensile data is absent in stock; that gap is the source-build pair.
- Evidence:
  - `upstream.lock.json` — rocm.version 7.2.4
  - `chips/amd/gfx1010/profile.json` — Stock ROCm 7.2.4 ships NO gfx1010 Tensile data for FP16
- Install:
  - Stock rocBLAS ships with ROCm 7.2.4. Skip if librocblas.so is present.

### MIOpen (`miopen`)

- Upstream: https://github.com/ROCm/MIOpen
- Pinned lane: ships-with-rocm-7.2.4 (pinned)
- Latest lane: rocm-7.2.3 (tracked)
- Note: Records cite MIOpen as part of the ROCm 7.2.4 tree. No separate MIOpen version is cited. Detect and skip when the ROCm library is present.
- Evidence:
  - `rocm_doctor.py` — ADAPTER miopen libMIOpen.so
  - `evidence/jobs/job-20261211-dbg3.py` — hipcc link -lMIOpen against /opt/rocm-7.2.4
  - `campaigns/fp8-2000/CAMPAIGN-LOG.md` — MIOpen probe on the ROCm 7.2.4 stack
- Install:
  - MIOpen normally ships with ROCm 7.2.4. If libMIOpen.so is present, skip.
  - If missing, install the ROCm 7.2.4 MIOpen package that matches the measured stack. Do not float to latest.

### rocWMMA headers (`rocwmma-headers`)

- Upstream: https://github.com/ROCm/rocm-libraries
- Pinned lane: 7.2.4 (pinned)
- Latest lane: therock-10.2 (tracked)
- Note: Campaign and gap records cite rocWMMA 7.2.4 headers.
- Evidence:
  - `campaigns/README.md` — rocWMMA 7.2.4 headers contain zero swmma mentions
  - `reports/gaps-rx-9070-xt.json` — rocWMMA 7.2.4 headers
- Install:
  - Install rocWMMA headers from the ROCm 7.2.4 stack if missing.

### PyTorch ROCm torch lane (`pytorch-rocm`)

- Upstream: https://github.com/pytorch/pytorch
- Pinned lane: 2.11.0+rocm7.2 (pinned)
- Latest lane: v2.16.0 (tracked)
- Note: gfx1201 findings cite torch 2.11.0+rocm7.2. gfx1036 grid cells cite a separate shim lane torch 2.5.1+rocm6.2; that older lane is recorded, not substituted for the 7.2.4 torch pin.
- Evidence:
  - `chips/amd/gfx1201/findings.json` — torch 2.11.0+rocm7.2 on the #18474 reproduction
  - `findings-ledger.json` — #18474 round 2 ... torch 2.11.0+rocm7.2
  - `chips/amd/gfx1036/profile.json` — torch 2.5.1+rocm6.2 (venv-torch62) iGPU shim lane
- Install:
  - Install the cited torch 2.11.0+rocm7.2 wheel for the gfx1201 torch lane.
  - Keep the gfx1036 shim venv at torch 2.5.1+rocm6.2 when reproducing those cells.
  - Do not float to the latest torch.

### Vulkan / Mesa RADV (`vulkan-radv`)

- Upstream: https://gitlab.freedesktop.org/mesa/mesa
- Pinned lane: RADV 25.2.8 / Vulkan 1.4.318 (pinned)
- Latest lane: needs-watch (needs-watch)
- Note: Vulkan lane record. Packed-dot Windows driver evidence is a different stack and is not this pin.
- Evidence:
  - `VULKAN-LANE.md` — Mesa RADV 25.2.8, Vulkan 1.4.318
  - `vulkan-lane.json` — mesa_radv 25.2.8, vulkan_device_api 1.4.318
- Install:
  - Install the Mesa RADV / vulkaninfo stack that reports RADV 25.2.8 and Vulkan 1.4.318 when reproducing the Vulkan lane.
  - Do not float Mesa to latest without a new rig record.

### aiter (`aiter`)

- Upstream: https://github.com/ROCm/aiter
- Pinned lane: UNPINNED / needs-evidence (unpinned)
- Latest lane: v0.1.34 (tracked)
- Note: UNPINNED / needs-evidence. Campaign log queues an aiter repo test; no aiter version or commit is cited in chips/, findings, profiles, or harness docs.
- Evidence:
  - `campaigns/fp8-2000/CAMPAIGN-LOG.md` — queued repo tests include aiter; no version cited
- Install:
  - Do not install a floated aiter build. Wait for Joe's C6 rig pass to record the version that belongs on this manifest.

### hipBLASLt + rocBLAS source-build pair (`hipblaslt-rocblas-source-pair`)

- Upstream: https://github.com/ROCm/rocm-libraries
- Pinned lane: UNPINNED / needs-evidence (unpinned)
- Latest lane: therock-10.2 (tracked)
- Note: UNPINNED / needs-evidence for the hipBLASLt gfx1010 source commit. rocBLAS gfx1010 fork commit d8bdea70 is cited in upstream.lock.json. Side prefixes ~/rocblas-gfx1010-install and ~/hipblaslt-gfx1010-install are cited. Joe's C6 pass fills the missing hipBLASLt commit.
- Evidence:
  - `chips/amd/gfx1010/profile.json` — from-source rocBLAS + staged hipBLASLt side installs
  - `upstream.lock.json` — fork-branch-gfx1010-rocblas commit d8bdea70; side_installs rocblas-gfx1010
  - `lib_build.py` — hipBLASLt/rocBLAS side-prefix build pattern
  - `fixpacks/generate.py` — ~/rocblas-gfx1010-install and ~/hipblaslt-gfx1010-install
- Install:
  - Build only the missing side of the pair into a side prefix. Stock /opt/rocm stays untouched.
  - Use rocBLAS gfx1010 commit d8bdea70 from upstream.lock.json.
  - Do not invent a hipBLASLt gfx1010 commit; leave that pin UNPINNED until a rig record cites it.

### ASAN-instrumented diagnostic builds (`asan-diagnostic`)

- Upstream: https://github.com/ROCm/llvm-project
- Pinned lane: UNPINNED / needs-evidence (unpinned)
- Latest lane: therock-10.2 (tracked)
- Note: UNPINNED / needs-evidence. No chip record, finding, profile, or harness doc cites an ASAN toolchain version or instrumented build commit.
- Evidence:
  - `LEARNING.md` — C6 dependency check; no chip record cites an ASAN version
- Install:
  - Do not invent an ASAN pin. Joe's C6 rig pass records the instrumented build that belongs here.

### glslang / glslangValidator (`glslang`)

- Upstream: https://github.com/KhronosGroup/glslang
- Pinned lane: 15.1.0 (pinned)
- Latest lane: 16.7.0 (tracked)
- Note: Records cite glslangValidator 15.1.0 as the toolchain that could not emit the needed shaders. That is the measured pin. A newer glslang that can express VK_EXT_shader_float8 is required for the native-FP8 Vulkan grading leg, but no record cites that newer version: the replacement stays UNPINNED / needs-evidence.
- Evidence:
  - `campaigns/packed-dot/EVIDENCE.md` — glslangValidator 15.1.0 could not emit sdot from GLSL
  - `campaigns/packed-dot/RESULTS-packeddot.md` — glslangValidator 15.1.0 cannot emit sdot from GLSL
  - `campaigns/packed-dot/EVIDENCE.md` — C1 Vulkan harness found VK_EXT_shader_float8 on RADV; compiler column still walled by the old shader toolchain
- Install:
  - Detect the installed glslangValidator version.
  - 15.1.0 matches the measured (too-old) toolchain.
  - Do not invent a newer glslang version. Joe's C6 pass records the version that can express VK_EXT_shader_float8.

### SPIRV-Tools (spirv-val / spirv-as) (`spirv-tools`)

- Upstream: https://github.com/KhronosGroup/SPIRV-Tools
- Pinned lane: UNPINNED / needs-evidence (unpinned)
- Latest lane: v2026.5 (tracked)
- Note: UNPINNED / needs-evidence. Records cite spirv-val / spirv-as use, not a SPIRV-Tools version. The current shader toolchain is too old for VK_EXT_shader_float8; the replacement version is not cited.
- Evidence:
  - `campaigns/packed-dot/EVIDENCE.md` — spirv-val clean; no SPIRV-Tools version
  - `campaigns/packed-dot/RESULTS-packeddot.md` — spirv-as rejects the packed-format text token; no version
- Install:
  - Do not float SPIRV-Tools to latest. Wait for a rig record that cites the version.

## Pin corrections

A wrong pin is fixed by a pull request that cites a rig record measured on the newer version. Preference, latest-upstream, or an uncited version is not evidence. The latest-lane watcher never edits the pinned lane.

## Container images

A machine needs the GPU driver plus one image pull. Dockerfiles in `containers/` are generated from this manifest:

- `containers/Dockerfile.pinned` — measured ROCm 7.2.4 stack
- `containers/Dockerfile.latest` — latest-lane snapshot

Images publish to GHCR as `ghcr.io/<repo>:rocm<version>-YYYY-MM-DD` plus a rolling `pinned` or `latest` tag. Each image embeds `/opt/anychip/image-manifest.json`. Host-provided driver and deferred source builds are labelled, not silently skipped. The image workflow is not a required check.
