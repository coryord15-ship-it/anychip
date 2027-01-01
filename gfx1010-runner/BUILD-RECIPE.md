# Build recipe — `~/hipblaslt-gfx1010-install` (hipBLASLt for gfx1010)

How the from-source hipBLASLt side-install on the Linux box was built,
reconstructed from the project record on 2027-01-01
(AI-assisted (Muse)). Every value below is sourced; what the record
does **not** contain is listed under "Named gaps" — nothing there is
guessed.

## Target and stack

- Product: hipBLASLt + TensileLite library with gfx1010 (RX 5700 XT,
  `1002:731f`) support — a target stock ROCm ships no library for.
- Install prefix: `~/hipblaslt-gfx1010-install` on the box
  (bin/include/lib/libexec/share).
- ROCm **7.2.4** (`/opt/rocm-7.2.4`), Ubuntu 24.04.5. Stock
  `/opt/rocm` is never modified; this is a side prefix, used via
  `-I/-L` + rpath or `LD_LIBRARY_PATH` (see `run_verification.py`).

## Source and patch

- Base tree: rocm-libraries **pristine `a834f960`** (box git log shows
  `a834f9604`, "feat(integration-tests): dynamic tolerance for conv
  backward outputs; engine allowances in the TOML (#16835)"),
  checked out at `~/src/rocm-libraries`, git-clean. The same commit
  is pinned in `upstream.lock.json` (`rocm-libraries-pristine`).
- Working copy: `~/src/rocm-libraries-1010lt` (a copy of the pristine
  tree; its HEAD is the same `a834f9604` — all changes are the patch
  below, applied to the worktree).
- Patch: `upstream-drafts/packet-stage12/worktree-patch-set-through-stage12.patch`
  in this repo — 93,937 B, sha256
  `20d318918d7f49df193b948a77722bd1a6080faf0154f4eabaefacb47e430e3d`.
  It contains 8 file diffs: 6 modified sources
  (`tensilelite_supported_architectures.cmake`,
  `Components/ComputeStoreVgprs.py`, `Components/LocalRead.py`,
  `Components/MAC_F16_HPA.py`, `KernelWriterAssembly.py`,
  `rocRoller/Register_impl.hpp`) and 2 new gfx1010 seed logic files
  (`Logic/asm_full/gfx1010/Equality/gfx1010_Cijk_Ailk_Bjlk_DD_seed.yaml`,
  `Logic/asm_full/gfx1010/GridBased/gfx1010_Cijk_Ailk_Bjlk_SS_seed.yaml`).
  Apply with `git apply` in the worktree.

## Configure (reconstructed from CMakeCache.txt)

The literal original configure command was not recorded (it predates
the Stage 1 records; Stage 1 found the tree already configured).
The command below reproduces it from the values read out of
`~/hipblaslt-1010-build/CMakeCache.txt` on 2027-01-01 (Joe Link job
`20270101-114517-recon-install`) — every flag is a verbatim cache
value:

```sh
cmake -S ~/src/rocm-libraries-1010lt/projects/hipblaslt \
      -B ~/hipblaslt-1010-build \
      -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_CXX_COMPILER=/opt/rocm-7.2.4/bin/amdclang++ \
      -DCMAKE_C_COMPILER=/opt/rocm-7.2.4/bin/amdclang \
      -DCMAKE_PREFIX_PATH=/opt/rocm-7.2.4 \
      -DGPU_TARGETS=gfx1010 \
      -DCMAKE_INSTALL_PREFIX=~/hipblaslt-gfx1010-install
```

(The cache also carries `GPU_BUILD_TARGETS=gfx1010`, which the build
system derives itself. The `-S` project directory is inferred from
the build-tree layout and the codegen paths in the record; see gaps.)

## Build and install

```sh
cmake --build ~/hipblaslt-1010-build -j"$(nproc)"   # then the install target
cmake --install ~/hipblaslt-1010-build             # or: cmake --build ... --target install
```

- The on-box build log is `~/stage2-seed/build_install1.log`
  (Dec 12, 2026). The build completed in Stage 2 after an earlier
  attempt died at the TensileLogic stamp with
  `No files found in .../library for architectures: gfx1010` —
  that wall is exactly what the patch's two seed logic files remove.
- TensileLite standalone work (logic validation, create-library)
  needs the environment the generated build rule uses, verbatim from
  the project record (`stage2-seed-validation.md`):

```sh
/usr/bin/cmake -E env \
  PYTHONPATH=$WT/projects/hipblaslt/tensilelite:$BUILD/tensilelite/rocisa/rocisa/.. \
  LD_LIBRARY_PATH=$BUILD/tensilelite/rocisa/rocisa:$BUILD/tensilelite:$BUILD/origami \
  PATH=/opt/rocm-7.2.4/bin:... \
  -- /usr/bin/python3 -m tensilelite <cmd> ...
# validation:  -m tensilelite logic <LOGIC> --architecture gfx1010 --use-bundled-known-bugs --check-all
# generation:  -m tensilelite create-library --architecture=gfx1010 \
#                --cxx-compiler=/opt/rocm-7.2.4/bin/amdclang++ \
#                --disable-asm-comments <LOGIC> <OUT> HIP
```
  (with `$WT` = the worktree, `$BUILD` = `~/hipblaslt-1010-build`;
  bare `python3 -m tensilelite` fails with a rocIsa ImportError.)

## Provenance of the on-box prefix (why it is not one clean build)

The prefix as it exists today is two layers, both recorded:

1. **Stage 2 (Dec 12, 2026):** the cmake build above, installed into
   the prefix.
2. **Stage 12 (Dec 12, 2026):** after the VALU writer fix, the
   gfx1010 library was regenerated with the fixed writer and the
   **8 writer-generated files were swapped into**
   `~/hipblaslt-gfx1010-install/lib/hipblaslt/library/gfx1010/`
   (pre-rebuild backup on the box at
   `~/stage12-work/install-pre-stage12-backup`;
   `hipblasltTransform_gfx1010.hsaco` is not writer-generated and
   was left untouched). Verification anchors: SS `.co` sha256
   `9a490338caa4bf51abcca29401e296580a40d02c5fc4aae5143cbb5dcebe8a4`,
   DD `.co` sha256
   `81531050706e2d1310a0ab20d4f6438d0e76a0e951fa332776589442262a7ccb` —
   byte-identical before/after the swap, as expected (FP32/FP64
   fragments are full registers; the fix only changes packed-FP16
   emission).

A from-scratch build of this recipe (pristine + full patch) produces
the fixed writer's output throughout, which the Stage 12 gate
verified end-to-end; it is not expected to be byte-identical to the
two-layer on-box prefix in the host binaries.

## Verification

`gfx1010-runner/run_verification.py` in this repo: the Stage 9 probe
gate (`probe_fp16.cpp`, committed beside this file) reports
`PROBE_FAILS=0` against the install (11 cases × 3 algorithms, exact
equality vs CPU FP64).

## Named gaps (not in the record — not invented here)

1. The literal original `cmake` configure command line; the recipe
   above is a cache-faithful reconstruction.
2. The exact `cmake --build` invocation (parallelism, target order)
   used for the Stage 2 install run; the build log survives, the
   command line does not.
3. Any environment variables set for the top-level build beyond the
   TensileLite block quoted above.
4. Whether the companion `~/rocblas-gfx1010-install` (45 MB on the
   box) follows the same configure shape — it is a separate build
   (fork branch `gfx1010-rocblas`, base `d8bdea70` per
   `upstream.lock.json`) and its recipe is not reconstructed here.
