# Job: sglang gfx1201 serve baseline (test 3, part 2)
# Run AFTER ft-sglang-install.py, ONLY when the FP8-2000 campaign is finished.
# One small model end-to-end: Qwen/Qwen3-4B BF16 (~8 GB, fits 16 GB).
# Measures prefill + decode throughput from timed requests; logs every break.
import subprocess, os, sys, time, json, urllib.request

VENV = os.path.expanduser("~/sglang-test-venv")
PY = os.path.join(VENV, "bin/python")
MODEL = "Qwen/Qwen3-4B"
PORT = 31000
LOG = os.path.expanduser("~/first-tests/sglang")
os.makedirs(LOG, exist_ok=True)
os.environ["HIP_VISIBLE_DEVICES"] = "0"

def post(path, payload, timeout=600):
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read()), time.time() - t0

print("== download model ==", flush=True)
r = subprocess.run([PY, "-c",
    f"from huggingface_hub import snapshot_download; p=snapshot_download('{MODEL}'); print(p)"],
    capture_output=True, text=True, timeout=3600)
print((r.stdout + r.stderr)[-800:], flush=True)
if r.returncode != 0:
    print("DOWNLOAD_FAILED"); sys.exit(1)
model_path = r.stdout.strip().splitlines()[-1]

print("== launch server ==", flush=True)
srv_log = open(os.path.join(LOG, "server.log"), "w")
env = dict(os.environ, AMDGPU_TARGET="gfx1201")
cmd = [PY, "-m", "sglang.launch_server", "--model-path", model_path,
       "--port", str(PORT), "--host", "127.0.0.1",
       "--disable-cuda-graph", "--attention-backend", "triton",
       "--mem-fraction-static", "0.85", "--context-length", "8192",
       "--disable-radix-cache"]
srv = subprocess.Popen(cmd, stdout=srv_log, stderr=subprocess.STDOUT, env=env)
healthy = False
t0 = time.time()
while time.time() - t0 < 1200:
    if srv.poll() is not None:
        print("SERVER EXITED rc=", srv.returncode, flush=True)
        break
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=5) as resp:
            if resp.status == 200:
                healthy = True; break
    except Exception:
        pass
    if int(time.time() - t0) % 60 < 2:
        print(f"  ...waiting for health {int(time.time()-t0)}s", flush=True)
    time.sleep(5)
print("healthy:", healthy, "after", int(time.time() - t0), "s", flush=True)
if not healthy:
    print(open(os.path.join(LOG, "server.log")).read()[-4000:], flush=True)
    srv.kill(); print("FTSGLANG_SERVE_FAILED"); sys.exit(0)

results = {}
# correctness sniff
out, _ = post("/generate", {"text": "The capital of France is",
              "sampling_params": {"max_new_tokens": 16, "temperature": 0}})
txt = out["text"]
results["sniff"] = txt
print("sniff:", repr(txt), flush=True)

# prefill: ~1024-token prompt, 1 output token
prompt = "The history of the Roman Empire is a subject of enduring fascination. " * 60
out, dt = post("/generate", {"text": prompt,
               "sampling_params": {"max_new_tokens": 1, "temperature": 0}})
meta = out.get("meta_info", {})
results["prefill"] = {"wall_s": dt, "prompt_tokens": meta.get("prompt_tokens"),
                      "ttft_s": meta.get("e2e_latency")}
print("prefill:", results["prefill"], flush=True)

# decode: short prompt, 256 output tokens
out, dt = post("/generate", {"text": "Write a haiku about autumn leaves.",
               "sampling_params": {"max_new_tokens": 256, "temperature": 0}})
meta = out.get("meta_info", {})
ct = meta.get("completion_tokens", 256)
results["decode"] = {"wall_s": dt, "completion_tokens": ct,
                     "tok_per_s_wall": ct / dt if dt else None}
print("decode:", results["decode"], flush=True)

with open(os.path.join(LOG, "baseline.json"), "w") as f:
    json.dump(results, f, indent=1)
srv.terminate()
try: srv.wait(timeout=30)
except Exception: srv.kill()
print(json.dumps(results, indent=1), flush=True)
print("server log tail:", flush=True)
print(open(os.path.join(LOG, "server.log")).read()[-2000:], flush=True)
print("FTSGLANG_SERVE_DONE", flush=True)
