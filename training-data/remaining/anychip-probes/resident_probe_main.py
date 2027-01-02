# ==== Card 14 probe: which other on-PC llama.cpp builds are Vulkan
# builds AND new enough to load the Qwen4 GGUF (pre-tokenizer
# 'qwen4')? Short load attempts only; each server is killed after
# the observation window.
import json
import os
import subprocess
import time

MODEL = (r"D:\models\llm\unsloth\Qwen4-35B-A3B-GGUF"
         r"\Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf")
CANDS = [
    r"~\bob-endmodel\llamacpp\src_bob10\build\bin",
    r"~\bob-endmodel\issues\llamacpp-33039\zips\b12823",
    r"~\bob-endmodel\issues\llamacpp-33039\zips\b12716",
]
out = []


def probe(d):
    rec = {"dir": d}
    srv = os.path.join(d, "llama-server.exe")
    rec["has_server"] = os.path.isfile(srv)
    rec["has_vulkan_dll"] = os.path.isfile(
        os.path.join(d, "ggml-vulkan.dll"))
    if not (rec["has_server"] and rec["has_vulkan_dll"]):
        return rec
    log_path = os.path.join(os.getcwd(),
                            f"probe-{len(out)}-server.log")
    env = dict(os.environ)
    env["GGML_VK_VISIBLE_DEVICES"] = "0"
    with open(log_path, "wb") as logf:
        proc = subprocess.Popen(
            [srv, "-m", MODEL, "-ngl", "99", "-c", "2048",
             "--host", "127.0.0.1", "--port", "18092"],
            stdout=logf, stderr=subprocess.STDOUT, cwd=d, env=env)
        t0 = time.time()
        while time.time() - t0 < 45:
            if proc.poll() is not None:
                break
            time.sleep(2)
        alive = proc.poll() is None
        if alive:
            proc.terminate()
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=20)
        rec["still_loading_or_loaded_at_45s"] = alive
        rec["exit"] = proc.poll()
    with open(log_path, "rb") as fh:
        text = fh.read().decode("utf-8", "replace")
    rec["tokenizer_error"] = "unknown pre-tokenizer" in text
    rec["log_tail"] = text[-1500:]
    return rec


def main():
    print("ANYCHIP CARD 14 - BUILD PROBE", flush=True)
    for i, d in enumerate(CANDS):
        rec = probe(d)
        out.append(rec)
        print("RESULT " + json.dumps(
            {"kind": "probe", "dir": d,
             "has_server": rec["has_server"],
             "has_vulkan_dll": rec["has_vulkan_dll"],
             "tokenizer_error": rec.get("tokenizer_error"),
             "alive45": rec.get("still_loading_or_loaded_at_45s")},
            separators=(",", ":")), flush=True)
        print(f"PROGRESS label=probe done={i + 1} total={len(CANDS)} "
              f"value={os.path.basename(os.path.dirname(d))}",
              flush=True)
    try:
        agent_dir = os.path.dirname(os.path.dirname(os.getcwd()))
        rpath = os.path.join(agent_dir, "anychip-results-probe.json")
        with open(rpath, "w", encoding="utf-8") as fh:
            json.dump(out, fh)
        print("RESULTS_FILE_WRITTEN " + rpath, flush=True)
    except Exception as exc:
        print(f"RESULTS_FILE_WRITE_FAILED: {type(exc).__name__}: {exc}",
              flush=True)
    print("=== ANYCHIP-RESIDENT-PROBE DONE (status=done) ===",
          flush=True)


main()
