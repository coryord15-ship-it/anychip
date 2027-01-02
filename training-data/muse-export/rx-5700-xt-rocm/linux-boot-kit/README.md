# Linux Boot Kit — for the 5700 XT Linux work

Built Dec 9, 2026, at Cory's direction: a Linux install for the external drive,
with a Linux Joe Link and everything the Linux-side GPU work needs, so the
Linux-native tests (Tensile kernel generation, native ROCm, native llama.cpp)
can run when Cory's home and boots into it.

## What's in the kit

- `make-drive.ps1` — STEP 1 on Windows. Downloads Ubuntu 24.04.3 LTS
  itself (SHA-256 verified against Canonical's published sums) and
  builds the boot USB with the autoinstall seed files on it.
- `agent/joe-link-linux.py` — the Linux Joe Link agent. Same shape as the
  Windows agent: port 8799, Tailscale-only access, job folders, 7200 s cap,
  PROGRESS bars, /watch page, reads the same queue.json. Stdlib only.
- `bootstrap/run-once.sh` — the first-boot script. Installs build tools,
  makes the gfx1010 ROCm venv (same pip-nightly route as Windows), clones
  rocm-libraries (Tensile) and llama.cpp, mounts the Windows drive
  READ-ONLY at /mnt/windows and links the LM Studio models folder (no
  16 GB copies), installs the agent as a user service.
- `payload/` — the project record: the full Test Record, the library
  catalog, the FSR feasibility doc, every job script version from the
  Windows runs, and queue.json. The Linux runs start from the same record.
- `autoinstall/user-data.txt` — OPTIONAL unattended-install config for
  Ubuntu 24.04 (see below).

## When you get home — the steps

Ubuntu is part of the kit's own flow — nothing to fetch separately.

1. On Windows, in this kit folder, run:
   `powershell -ExecutionPolicy Bypass -File .\make-drive.ps1`
   It downloads Ubuntu 24.04.3 LTS from Canonical, verifies the SHA-256
   against Canonical's published checksum (aborts on any mismatch), and
   builds the boot USB with the autoinstall seed files included. It makes
   you type the disk number and the word ERASE before touching a drive.
2. Reboot and boot from the USB. The install runs itself EXCEPT the disk
   screen — the autoinstall deliberately has no storage section, so it
   stops there and YOU pick the external drive. The Windows drive can
   never be picked by the automation.
3. After it boots into Linux, copy this kit folder over (USB stick is
   fine) and in a terminal: `bash linux-boot-kit/bootstrap/run-once.sh`
   It prints a big READY banner at the end. One human step remains:
   `sudo tailscale up` (log in once) — after that Joe can reach the box
   and start submitting Linux jobs the same way as Windows jobs.
4. Boot back to Windows any time — nothing on the Windows side is touched;
   Linux only ever mounts it read-only.

## Honest limits

- The kit is BUILT and syntax-checked, not boot-tested — the first real
  test is the first boot at home. The bootstrap logs everything to
  ~/joe-link-bootstrap.log and is safe to re-run.
- The gfx1010 pip-nightly index name in the bootstrap is the documented
  pattern; if AMD's index differs, that one step logs a warning and the
  rest of the kit still lands — fix the index, re-run.
- rocminfo/GPU visibility on RDNA1 under Ubuntu's in-kernel amdgpu is
  expected to work (Linux was ROCm's home turf for this card), but it is
  verified on first boot, not before.
