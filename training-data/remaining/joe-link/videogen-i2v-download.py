# videogen-i2v-download.py -- download Wan 2.2 14B I2V model pair + Wan 2.1 VAE
# into the existing ComfyUI install on D:\videogen. Downloads only from the
# Comfy-Org Hugging Face repo. No autostart changes, no server start, no GPU
# work, no deletes: a size mismatch is a loud FAIL and partial files stay put
# so a rerun resumes them.
import os
import shutil
import subprocess
import sys
import time

START = time.time()
ROOT = r"D:\videogen"
PORTABLE_DIR = os.path.join(ROOT, "ComfyUI_windows_portable")
COMFY = os.path.join(PORTABLE_DIR, "ComfyUI")

HF = "https://huggingface.co/Comfy-Org/Wan_2.2_ComfyUI_Repackaged/resolve/main/split_files/"
MODELS = [
    (HF + "diffusion_models/wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors",
     os.path.join(COMFY, "models", "diffusion_models", "wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors"),
     14294742832),
    (HF + "diffusion_models/wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors",
     os.path.join(COMFY, "models", "diffusion_models", "wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors"),
     14294742832),
    (HF + "vae/wan_2.1_vae.safetensors",
     os.path.join(COMFY, "models", "vae", "wan_2.1_vae.safetensors"),
     253815318),
]
TOTAL_BYTES = sum(m[2] for m in MODELS)


def log(msg):
    print(msg, flush=True)


def fail(msg):
    log("I2V DOWNLOAD FAIL: %s" % msg)
    log("=== I2V DOWNLOAD DONE (FAILED) in %.1f s ===" % (time.time() - START))
    sys.exit(1)


def download(url, dest, expected_size, cap_seconds=7200):
    """curl with resume; progress line every 30 s; exact-size verify."""
    if os.path.isfile(dest) and os.path.getsize(dest) == expected_size:
        log("  already complete, skipping: %s" % os.path.basename(dest))
        return
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    log("  downloading %s (%.2f GB) ..." % (os.path.basename(dest), expected_size / 1e9))
    cmd = ["curl.exe", "-L", "--fail", "-C", "-", "--retry", "5", "--retry-delay", "10",
           "--connect-timeout", "30", "-s", "-o", dest, url]
    try:
        proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except Exception as e:
        fail("could not start curl for %s: %s" % (url, e))
    deadline = time.time() + cap_seconds
    last_print = 0.0
    while proc.poll() is None:
        if time.time() > deadline:
            proc.kill()
            fail("download timed out after %d s: %s" % (cap_seconds, url))
        if time.time() - last_print >= 30:
            last_print = time.time()
            have = os.path.getsize(dest) if os.path.isfile(dest) else 0
            log("    %s: %.2f / %.2f GB (%.0f%%), %.0f s elapsed"
                % (os.path.basename(dest), have / 1e9, expected_size / 1e9,
                   100.0 * have / expected_size, time.time() - START))
        time.sleep(5)
    if proc.returncode != 0:
        fail("curl exited %d for %s" % (proc.returncode, url))
    have = os.path.getsize(dest) if os.path.isfile(dest) else -1
    if have != expected_size:
        fail("size mismatch for %s: got %d, expected %d" % (dest, have, expected_size))
    log("  verified %s: %d bytes" % (os.path.basename(dest), have))


log("=== VIDEOGEN I2V DOWNLOAD: Wan 2.2 14B I2V pair + Wan 2.1 VAE (%.2f GB total) ===" % (TOTAL_BYTES / 1e9))
if not os.path.isdir("D:\\"):
    fail("D: drive not present")
if not os.path.isfile(os.path.join(COMFY, "main.py")):
    fail("ComfyUI install not found at %s (run videogen-setup-1 first)" % COMFY)
total, used, free = shutil.disk_usage("D:\\")
log("D: free %.1f GB" % (free / 1e9))
if free < 32e9:
    fail("D: free space under 32 GB")

for url, dest, size in MODELS:
    download(url, dest, size)

log("I2V DOWNLOAD OK: all three files in place and size-verified")
for url, dest, size in MODELS:
    log("  %s -> %s (%d bytes)" % (os.path.basename(dest), dest, os.path.getsize(dest)))
log("=== I2V DOWNLOAD DONE in %.1f s ===" % (time.time() - START))
