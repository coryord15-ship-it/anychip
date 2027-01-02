# Bug Record: Wan 2.2 TI2V-5B renders rainbow mosaic ("abnormal colors") on RX 9070 XT, Windows, ROCm 7.2.1

Recorded Dec 1, 2026, from a live run on Cory's PC. Status: **ROOT CAUSE ISOLATED the same night** — the AOTriton efficient-attention path (suspect #1) is confirmed; `--use-split-cross-attention` produces clean output (see Isolation Results). Draft issue text at the bottom, updated with the fix, ready to post on Cory's word.

## Summary

ComfyUI's official Wan 2.2 TI2V-5B text-to-video workflow completes successfully on an RX 9070 XT under the official ComfyUI Windows portable (AMD build, ROCm 7.2.1), but every frame of the output is rainbow mosaic noise. The prompted scene is faintly visible through the noise (composition and colors are in the right places), so the model ran and understood the prompt; the pixel values are wrong-but-finite. AMD's ROCm 7.2.1 release notes already list "Abnormal colors may be observed when running the ComfyUI Wan2.2 TI2V 5B model on some Radeon graphics products" as a known issue (filed under Linux, naming the Radeon AI PRO R9700). This record extends that data point to **Windows 11 + RX 9070 XT (gfx1201) + the official AMD portable build**, with log evidence pointing at two concrete suspects (below).

## Environment (all verified live on the machine)

- GPU: AMD Radeon RX 9070 XT, arch **gfx1201**, 16 GB (16304 MB per ComfyUI)
- Driver: 32.0.32029.2010 (Adrenalin 26.11.2)
- OS: Windows 11 Pro, build 26300
- CPU/RAM: Ryzen 9 9900X3D, 32 GB DDR5-6400
- ComfyUI: **v0.46.0 Windows portable, AMD build** (`ComfyUI_windows_portable_amd.7z`, 1,702,415,528 bytes, from Comfy-Org/ComfyUI releases)
- Embedded torch: **2.9.1+rocm7.2.1**; ComfyUI startup log: "AMD arch: gfx1201", "ROCm version: (7, 2)"
- iGPU: Ryzen integrated graphics **disabled** in Device Manager (ConfigManagerErrorCode 22); torch sees exactly 1 device (the 9070 XT). Not a multi-GPU mix-up.

## Model files (byte-exact against the Comfy-Org repackaged repo)

- `wan2.2_ti2v_5B_fp16.safetensors` — 9,999,658,848 bytes (published sha256 of this file: 0a09fde7bc7f6a0d456f87acc914d3380bef60bc0f47f8ff0a94e2ae6a95ef76)
- `umt5_xxl_fp8_e4m3fn_scaled.safetensors` — 6,735,906,897 bytes
- `wan2.2_vae.safetensors` — 1,409,400,960 bytes (the correct 2.2 VAE for the 5B model)

## Workflow

Official template `video_wan2_2_5B_ti2v.json`, converted to API format, text-to-video only (image input removed). 832x480, 49 frames, 20 steps, cfg 5.0, sampler uni_pc, scheduler simple, ModelSamplingSD3 shift 8.0, seed 42, output 24 fps.
Prompt: "A red pickup truck towing a small white refrigerated trailer drives slowly across an empty restaurant parking lot at golden hour, warm sunlight, photorealistic, smooth camera pan."

Server flags for the garbled-but-successful run:
`--listen 127.0.0.1 --port 8188 --reserve-vram 3 --disable-smart-memory --disable-pinned-memory`

(Note: without the two `--disable-*` flags, the same workflow crashed earlier in KSampler's partial-load path with `torch.AcceleratorError: HIP error: invalid argument`. Recorded as a separate data point; the flags work around the crash but not the colors.)

## Result

- Run completed cleanly in 83.8 s total (server start + generation). History status: success.
- Output: valid MP4, 832x480, 49 frames, 24 fps, 2.04 s, 1,604,040 bytes.
- Picture: **every frame is rainbow mosaic noise**; the red truck and pale trailer shapes ghost through in roughly the right positions. Sample frames preserved (evidence bundle, below).

## Log evidence (from the run's own server log)

- `Using pytorch attention` — the AOTriton-gated pytorch attention path was enabled.
- `UserWarning: Using AOTriton backend for Efficient Attention forward...` (comfy/ops.py) — SDPA actually dispatched to the **AOTriton efficient-attention backend** during sampling.
- `VAE load device: cuda:0, offload device: cpu, dtype: torch.bfloat16` — the Wan 2.2 VAE decoded in **bfloat16**, and `Using pytorch attention in VAE` appears twice.
- The embedded torch's `torch/lib` contains `aotriton.images` with only **2 entries**, alongside `aotriton_v2.dll`.
- comfy-kitchen backends: `hip` available (adaln, apply_rope, ...), `eager` available, `triton` unavailable (no triton module), `cuda` disabled.
- Text encoder: MixedPrecisionOps, fp16. UNET: fp16, full load (9,536 MB).

## Ruled out

- Basic GPU compute: six micro-tests on the same torch build all pass (tensor add, fp16 linear .to(cuda), fp16 matmul, pinned memory, SDPA, conv2d).
- Wrong VAE file: correct `wan2.2_vae.safetensors`, byte-exact.
- File corruption: all downloads byte-exact against the repo.
- iGPU interference: iGPU disabled; single device visible.
- Prompt/workflow error: official template; scene composition is faintly present in the output.

## Suspects (ranked, to be isolated one variable at a time)

1. **AOTriton efficient-attention path** — enabled by ComfyUI on gfx1201 + ROCm >= 7.0; ComfyUI issue #15647 documents the `aotriton_supported()` probe returning True on builds whose kernel images don't actually work (on that reporter's build it crashed; a wrong-values variant fits this symptom). Test: `--use-split-cross-attention`, which skips the AOTriton block entirely.
2. **VAE decoding in bf16** — the high-compression Wan 2.2 VAE running at bfloat16. Test: `--fp32-vae`.
3. AMD's own ROCm 7.2.1 known issue for this exact model — if both tests fail, the bug is below ComfyUI and the record goes to AMD as-is.

## Evidence bundle (kept with this record)

- Clip: `~/workspace/videogen/rehearsal2-output.mp4` (also still on the PC at `D:\videogen\ComfyUI_windows_portable\ComfyUI\output\video\rehearsal2_00001_.mp4`)
- Sample frames: `~/workspace/videogen/rehearsal2-frame.png`, `frame-0.2.png`, `frame-1.9.png`
- Server log: on the PC at `D:\videogen\logs\comfy-server-2.log`
- Run scripts: `~/workspace/joe-link/videogen-rehearsal-2.py`, `videogen-logprobe-1.py`, `videogen-diag-1.py`

## Isolation results (Dec 1, 2026, same night)

- **Test 1 — `--use-split-cross-attention` added** (everything else identical: same prompt, seed 42, workflow, and the two disable flags): **CLEAN OUTPUT.** Run completed in 103.9 s; MP4 832x480, 49 frames, 1,255,679 bytes; frames are coherent — the truck, trailer box, restaurant, and golden-hour light all render correctly. Sample frame: `~/workspace/videogen/rehearsal3-frame.png`; clip: `~/workspace/videogen/rehearsal3-output.mp4`.
- **Conclusion:** suspect #1 confirmed. The AOTriton efficient-attention backend produces wrong-but-finite values for this model on this stack; bypassing it (split cross attention skips the AOTriton-gated pytorch-attention block in ComfyUI's model management) fixes the picture completely. Suspect #2 (VAE in bf16) is **exonerated** — the VAE still decoded in bf16 in the fixed run.
- **Cost of the workaround:** 103.9 s vs 83.8 s for the same clip (~24% slower). Acceptable until the AOTriton probe fix (ComfyUI PR #15648) or a corrected torch wheel lands.
- Test 2 (`--fp32-vae`) was **not run** — unnecessary once Test 1 produced a clean picture with the VAE unchanged.

## Related public record

- AMD ROCm 7.2.1 release notes, Radeon limitations page: "Abnormal colors may be observed when running the ComfyUI Wan2.2 TI2V 5B model on some Radeon graphics products, such as the Radeon AI PRO R9700." (listed under Linux known issues)
- Comfy-Org/ComfyUI #15647 (AOTriton probe / HIP invalid argument on gfx1201) and PR #15648 (verify AOTriton kernels actually launch).

---

## DRAFT ISSUE TEXT (post on Cory's word — Comfy-Org/ComfyUI or ROCm/ROCm)

**Title:** Wan 2.2 TI2V-5B output is rainbow mosaic on RX 9070 XT (gfx1201), Windows portable v0.46.0, torch 2.9.1+rocm7.2.1 — AOTriton attention active, VAE in bf16

**Body:**

Extending AMD's ROCm 7.2.1 known issue ("Abnormal colors ... Wan2.2 TI2V 5B", listed for Linux / R9700) with a Windows data point on consumer RDNA4:

- RX 9070 XT (gfx1201), driver 32.0.32029.2010, Windows 11 Pro build 26300
- ComfyUI v0.46.0 Windows portable (AMD build), torch 2.9.1+rocm7.2.1, ROCm (7, 2)
- Official TI2V-5B template, T2V, 832x480, 49 frames, 20 steps, uni_pc/simple, shift 8.0, seed 42; model files byte-exact vs the Comfy-Org repackaged repo (fp16 UNET, fp8 umt5, wan2.2 VAE)
- Server flags: `--disable-smart-memory --disable-pinned-memory --reserve-vram 3` (without the disable flags the run instead crashes in KSampler partial load with HIP invalid argument)

The run completes successfully (~84 s) and writes a valid MP4, but every frame is rainbow mosaic noise with the prompted scene faintly visible — wrong-but-finite values, not NaN/black.

From the server log:
- `Using pytorch attention`
- `UserWarning: Using AOTriton backend for Efficient Attention forward...`
- `VAE load device: cuda:0, offload device: cpu, dtype: torch.bfloat16` and `Using pytorch attention in VAE`
- `torch/lib/aotriton.images` exists with 2 entries

Basic GPU compute on the same torch build passes micro-tests (fp16 matmul, SDPA, conv2d). iGPU is disabled; torch sees one device. **Update (same night): isolation test complete — adding `--use-split-cross-attention` (which skips the AOTriton-gated attention block) produces a completely clean clip with everything else identical, at ~24% more time (103.9 s vs 83.8 s). The VAE still decoded in bf16 in the fixed run, so the VAE is not the cause; the AOTriton efficient-attention path is.**
