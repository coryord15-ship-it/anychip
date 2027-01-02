# videogen-setup-1.py -- install ComfyUI (official AMD portable) + Wan 2.2 TI2V-5B
# model files on D:\videogen. Downloads only from Comfy-Org GitHub, Comfy-Org
# Hugging Face, and (fallback extractor only) 7-zip.org. No autostart changes,
# no deletes except none at all: a size mismatch is a loud FAIL, files stay put.
import os
import shutil
import subprocess
import sys
import time

START = time.time()
ROOT = r"D:\videogen"
DL = os.path.join(ROOT, "downloads")
PORTABLE_DIR = os.path.join(ROOT, "ComfyUI_windows_portable")
COMFY = os.path.join(PORTABLE_DIR, "ComfyUI")
EMBED_PY = os.path.join(PORTABLE_DIR, "python_embeded", "python.exe")

PORTABLE_URL = "https://github.com/Comfy-Org/ComfyUI/releases/download/v0.46.0/ComfyUI_windows_portable_amd.7z"
PORTABLE_SIZE = 1702415528
SEVENZR_URL = "https://www.7-zip.org/a/7zr.exe"
SEVENZR_SIZE = 602624

HF = "https://huggingface.co/Comfy-Org/Wan_2.2_ComfyUI_Repackaged/resolve/main/split_files/"
MODELS = [
    (HF + "diffusion_models/wan2.2_ti2v_5B_fp16.safetensors",
     os.path.join(COMFY, "models", "diffusion_models", "wan2.2_ti2v_5B_fp16.safetensors"),
     9999658848),
    (HF + "text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors",
     os.path.join(COMFY, "models", "text_encoders", "umt5_xxl_fp8_e4m3fn_scaled.safetensors"),
     6735906897),
    (HF + "vae/wan2.2_vae.safetensors",
     os.path.join(COMFY, "models", "vae", "wan2.2_vae.safetensors"),
     1409400960),
]


def log(msg):
    print(msg, flush=True)


def fail(msg):
    log("SETUP FAIL: %s" % msg)
    log("=== SETUP DONE (FAILED) in %.1f s ===" % (time.time() - START))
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


log("=== VIDEOGEN SETUP 1: ComfyUI AMD portable + Wan 2.2 TI2V-5B ===")
if not os.path.isdir("D:\\"):
    fail("D: drive not present")
total, used, free = shutil.disk_usage("D:\\")
log("D: free %.1f GB" % (free / 1e9))
if free < 40e9:
    fail("D: free space under 40 GB")
os.makedirs(DL, exist_ok=True)

# --- step 1: portable build ---
log("STEP 1: ComfyUI portable (AMD, v0.46.0)")
archive = os.path.join(DL, "ComfyUI_windows_portable_amd.7z")
download(PORTABLE_URL, archive, PORTABLE_SIZE)

# --- step 2: extract ---
log("STEP 2: extract portable")
main_py = os.path.join(COMFY, "main.py")
if os.path.isfile(main_py):
    log("  already extracted: %s" % main_py)
else:
    extracted = False
    # try Windows bsdtar first
    try:
        out = subprocess.run(["tar.exe", "-xf", archive, "-C", ROOT],
                             capture_output=True, text=True, timeout=1800,
                             encoding="utf-8", errors="replace")
        log("  tar exit %d" % out.returncode)
        extracted = os.path.isfile(main_py)
    except Exception as e:
        log("  tar attempt error: %s" % e)
    if not extracted:
        log("  tar route failed; falling back to 7zr.exe")
        seven = os.path.join(DL, "7zr.exe")
        download(SEVENZR_URL, seven, SEVENZR_SIZE, cap_seconds=600)
        try:
            out = subprocess.run([seven, "x", archive, "-o" + ROOT, "-y"],
                                 capture_output=True, text=True, timeout=1800,
                                 encoding="utf-8", errors="replace")
            log("  7zr exit %d" % out.returncode)
        except Exception as e:
            fail("7zr extraction error: %s" % e)
        extracted = os.path.isfile(main_py)
    if not extracted:
        fail("extraction did not produce %s" % main_py)
log("  ComfyUI at %s" % COMFY)
if not os.path.isfile(EMBED_PY):
    fail("embedded python missing: %s" % EMBED_PY)

# --- step 3: model files ---
log("STEP 3: Wan 2.2 TI2V-5B model files")
for url, dest, size in MODELS:
    download(url, dest, size)

# --- step 4: torch / GPU check with the embedded python ---
log("STEP 4: ROCm torch check (embedded python)")
probe = (
    "import torch;"
    "print('torch', torch.__version__);"
    "print('cuda_avail', torch.cuda.is_available());"
    "print('device', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none');"
    "print('vram_gb', round(torch.cuda.get_device_properties(0).total_memory/1e9,2) if torch.cuda.is_available() else 0)"
)
try:
    out = subprocess.run([EMBED_PY, "-B", "-s", "-c", probe], capture_output=True, text=True,
                         timeout=300, encoding="utf-8", errors="replace", cwd=COMFY)
    for line in (out.stdout or "").strip().splitlines():
        log("  torch: %s" % line)
    if out.returncode != 0:
        fail("torch probe exit %d: %s" % (out.returncode, (out.stderr or "")[-500:]))
    if "cuda_avail True" not in (out.stdout or ""):
        fail("torch does not see the GPU (cuda_avail not True)")
except Exception as e:
    fail("torch probe error: %s" % e)

log("SETUP OK: ComfyUI portable + Wan 2.2 TI2V-5B in place, GPU visible to torch")
log("=== SETUP DONE in %.1f s ===" % (time.time() - START))
