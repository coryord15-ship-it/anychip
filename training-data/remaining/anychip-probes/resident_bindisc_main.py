# ==== Card 14 binary check: which candidate llama.cpp builds are
# complete Vulkan builds? List bin dirs, look for ggml-vulkan.dll,
# and run llama-bench --list-devices on the two standalone candidates.
import json
import os
import subprocess

CANDS = [
    r"~\.unsloth\llama.cpp\build\bin\Release",
    r"~\bob-endmodel\llamacpp\vulkan",
    r"~\.lmstudio\extensions\backends"
    r"\llama.cpp-win-x86_64-vulkan-avx2-2.89.0",
]
out = []


def main():
    print("ANYCHIP CARD 14 - BINARY CHECK", flush=True)
    for d in CANDS:
        rec = {"dir": d, "exists": os.path.isdir(d), "files": []}
        if rec["exists"]:
            for fn in sorted(os.listdir(d)):
                p = os.path.join(d, fn)
                if os.path.isfile(p):
                    rec["files"].append(
                        {"name": fn, "size": os.path.getsize(p)})
            bench = os.path.join(d, "llama-bench.exe")
            if os.path.isfile(bench):
                try:
                    r = subprocess.run(
                        [bench, "--list-devices"], capture_output=True,
                        text=True, timeout=120, cwd=d)
                    rec["list_devices_rc"] = r.returncode
                    rec["list_devices_out"] = (r.stdout + r.stderr)[:3000]
                except Exception as exc:
                    rec["list_devices_error"] = (
                        f"{type(exc).__name__}: {exc}")
        out.append(rec)
        print("RESULT " + json.dumps({"kind": "cand", **rec},
                                     separators=(",", ":")), flush=True)
        print(f"PROGRESS label=bindisc done={len(out)} total=3 "
              f"value={os.path.basename(d)}", flush=True)
    try:
        agent_dir = os.path.dirname(os.path.dirname(os.getcwd()))
        rpath = os.path.join(agent_dir, "anychip-results-bindisc.json")
        with open(rpath, "w", encoding="utf-8") as fh:
            json.dump(out, fh)
        print("RESULTS_FILE_WRITTEN " + rpath, flush=True)
    except Exception as exc:
        print(f"RESULTS_FILE_WRITE_FAILED: {type(exc).__name__}: {exc}",
              flush=True)
    print("=== ANYCHIP-RESIDENT-BINDISC DONE (status=done) ===",
          flush=True)


main()
