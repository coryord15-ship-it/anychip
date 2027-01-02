import json, os, subprocess

BASE = r"D:\tools\bisect30039"
MODEL_DIR = r"D:\models\work\bisect30039"
MODEL_URL = "https://huggingface.co/unsloth/Qwen3.5-9B-GGUF/resolve/main/Qwen3.5-9B-Q4_K_M.gguf"
MODEL_PATH = os.path.join(MODEL_DIR, "Qwen3.5-9B-Q4_K_M.gguf")

def run(cmd, timeout=120, cwd=None):
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, cwd=cwd)
        return r.returncode, (r.stdout or "") + (r.stderr or "")
    except Exception as e:
        return -1, f"ERR {e}"

def out(kind, **kw):
    print("RESULT " + json.dumps({"kind": kind, **kw}), flush=True)

os.makedirs(BASE, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

# 1. Locate shader compilers
hits = []
for root in [r"D:\tools\VulkanSDK", r"D:\tools\vsdk-extract", r"D:\tools\Vulkan-Headers"]:
    if not os.path.isdir(root):
        continue
    for dp, dns, fns in os.walk(root):
        if dp.count("\\") - root.count("\\") > 4:
            dns[:] = []
        for f in fns:
            if f.lower() in ("glslc.exe", "glslangvalidator.exe", "glslang.dll", "shaderc.dll"):
                hits.append(os.path.join(dp, f))
out("shader_tools", hits=hits[:12])

# 2. Model download (resume-capable)
if os.path.isfile(MODEL_PATH) and os.path.getsize(MODEL_PATH) > 5_000_000_000:
    out("model", status="already_present", size=os.path.getsize(MODEL_PATH))
else:
    rc, txt = run(["curl.exe", "-L", "--retry", "3", "-C", "-", "-o", MODEL_PATH, MODEL_URL], timeout=3600)
    size = os.path.getsize(MODEL_PATH) if os.path.isfile(MODEL_PATH) else 0
    out("model", status="downloaded" if rc == 0 else "FAILED", rc=rc, size=size, tail=txt.strip()[-200:])

# 3. Official release binaries for the endpoints
for tag in ["b10455", "b11429"]:
    d = os.path.join(BASE, "rel-" + tag)
    bench = os.path.join(d, "llama-bench.exe")
    if os.path.isfile(bench):
        out("release", tag=tag, status="already_present")
        continue
    os.makedirs(d, exist_ok=True)
    zip_url = f"https://github.com/ggml-org/llama.cpp/releases/download/{tag}/llama-{tag}-bin-win-vulkan-x64.zip"
    zip_path = os.path.join(BASE, f"llama-{tag}.zip")
    rc, txt = run(["curl.exe", "-L", "--retry", "3", "-o", zip_path, zip_url], timeout=1200)
    if rc != 0:
        out("release", tag=tag, status="DOWNLOAD_FAILED", rc=rc, tail=txt.strip()[-200:])
        continue
    rc, txt = run(["tar.exe", "-xf", zip_path, "-C", d], timeout=600)
    out("release", tag=tag, status="extracted" if os.path.isfile(bench) else "EXTRACT_FAILED",
        rc=rc, zip_size=os.path.getsize(zip_path), tail=txt.strip()[-200:])

# 4. Source clone for bisect builds (shallow since before b10455)
src = os.path.join(BASE, "src")
if not os.path.isdir(os.path.join(src, ".git")):
    rc, txt = run(["git", "clone", "--shallow-since=2026-08-01",
                   "https://github.com/ggml-org/llama.cpp", src], timeout=2400)
    out("clone", rc=rc, tail=txt.strip()[-300:])
else:
    out("clone", rc=0, tail="already cloned")
for sha in ["ad6c66839af3c5646fba8c6c2e2087a1e4e38948", "4bc272fd729bd094c0422e4b8353da8d2fec91f8",
            "fc82583e65ad753710fbd69a9244d9a35dca667a", "77d554b26d88c96a3dbc0e685233312f064c93ee",
            "37a215c9e909822fb8ebb72b5bd37623b0b9611f", "d81235049384534c167caea52b85a694f6103d14"]:
    rc, txt = run(["git", "-C", src, "cat-file", "-t", sha], timeout=30)
    out("commit_present", sha=sha[:9], present=(txt.strip() == "commit"))
rc, txt = run(["git", "-C", src, "log", "--oneline", "-1"], timeout=30)
out("clone_head", text=txt.strip()[:160])
print("PROGRESS label=setup done=1 total=1 value=done", flush=True)
