#!/usr/bin/env python3
"""Build the Joe Link job body for the hot-expert histogram run.
Embeds the corpus files and aggregate.py as zlib+base64 blobs with
sha256 checksums, so the job is one self-contained submission (no
Dropbox file staging). Output: job_body.py beside this file."""
import base64, hashlib, json, os, zlib

HERE = os.path.dirname(os.path.abspath(__file__))

def blob(path):
    data = open(path, "rb").read()
    return [hashlib.sha256(data).hexdigest(),
            base64.b64encode(zlib.compress(data, 9)).decode()]

payload = {
    "corpus": {name: blob(os.path.join(HERE, "corpus", f"class-{name}.txt"))
               for name in ("coding", "prose", "json", "math")},
    "aggregate": blob(os.path.join(HERE, "aggregate.py")),
}

TEMPLATE = r'''
# ==== AnyChip hot-expert histogram, leg 1 (RUN-PLAN.md, pre-registered).
# Capture route: llama-imatrix at b13721 counts every MoE routing hit.
# One bounded load per class via imatrix (loads, processes, exits).
# Q-tip starts DOWN and ends DOWN; release check at the end.
import base64, ctypes, hashlib, json, os, re, subprocess, sys, time
import urllib.request, zipfile, zlib

try:
    _k = ctypes.windll.kernel32
    _k.SetPriorityClass(_k.GetCurrentProcess(), 0x00004000)  # below-normal
except Exception:
    pass

PAYLOAD = %%PAYLOAD%%
BIN_DIR = r"D:\tools\llamacpp-vulkan-current"
WORK = r"D:\tools\hot-expert-run"
MODEL = (r"D:\models\llm\unsloth\Qwen4-35B-A3B-GGUF"
         r"\Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf")
FALLBACK_URL = ("https://github.com/ggml-org/llama.cpp/releases/download/"
                "b13721/llama-b13721-bin-win-vulkan-x64.zip")
CLASSES = ["coding", "prose", "json", "math"]
RESULTS = {"job": "anychip-hot-expert-histogram", "classes": {},
           "errors": []}
STEP = [0]
TOTAL = [7]


def progress(label):
    STEP[0] += 1
    print(f"PROGRESS label=hotexpert done={STEP[0]} total={TOTAL[0]} "
          f"value={label}", flush=True)


def result_line(kind, rec):
    print("RESULT " + json.dumps({"kind": kind, **rec},
                                 separators=(",", ":")), flush=True)


class MemStatus(ctypes.Structure):
    _fields_ = [("length", ctypes.c_ulong), ("mem_load", ctypes.c_ulong),
                ("total_phys", ctypes.c_ulonglong),
                ("avail_phys", ctypes.c_ulonglong),
                ("total_page", ctypes.c_ulonglong),
                ("avail_page", ctypes.c_ulonglong),
                ("total_virt", ctypes.c_ulonglong),
                ("avail_virt", ctypes.c_ulonglong),
                ("avail_ext", ctypes.c_ulonglong)]


def ram_avail_gb():
    ms = MemStatus()
    ms.length = ctypes.sizeof(MemStatus)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms))
    return ms.avail_phys / 1e9


def proc_present(image):
    r = subprocess.run(["tasklist", "/FI", f"IMAGENAME eq {image}"],
                       capture_output=True, text=True, timeout=30)
    return image.lower() in r.stdout.lower()


def list_devices(bench, pin):
    env = dict(os.environ)
    if pin is not None:
        env["GGML_VK_VISIBLE_DEVICES"] = pin
    r = subprocess.run([bench, "--list-devices"], capture_output=True,
                       text=True, timeout=180, cwd=os.path.dirname(bench),
                       env=env)
    return (r.stdout + r.stderr)


def fail(msg):
    RESULTS["errors"].append(msg)
    result_line("gate_fail", {"msg": msg})
    print("=== HOT-EXPERT-HISTOGRAM FAILED ===", flush=True)
    write_results_file()
    sys.exit(2)


def write_results_file():
    try:
        p = os.path.join(WORK, "hot-expert-results.json")
        with open(p, "w", encoding="utf-8") as fh:
            json.dump(RESULTS, fh, indent=1)
        print("RESULTS_FILE_WRITTEN " + p, flush=True)
    except Exception as exc:
        print(f"RESULTS_FILE_WRITE_FAILED: {exc}", flush=True)
    try:
        agent_dir = os.path.dirname(os.path.dirname(os.getcwd()))
        p2 = os.path.join(agent_dir, "anychip-results-hot-expert.json")
        with open(p2, "w", encoding="utf-8") as fh:
            json.dump(RESULTS, fh, indent=1)
        print("RESULTS_FILE_WRITTEN " + p2, flush=True)
    except Exception as exc:
        print(f"AGENT_RESULTS_WRITE_FAILED: {exc}", flush=True)


def main():
    os.makedirs(os.path.join(WORK, "corpus"), exist_ok=True)
    # ---- unpack payload, checksum-verified
    for name, (sha, b64z) in PAYLOAD["corpus"].items():
        data = zlib.decompress(base64.b64decode(b64z))
        if hashlib.sha256(data).hexdigest() != sha:
            fail(f"corpus checksum mismatch: {name}")
        with open(os.path.join(WORK, "corpus", f"class-{name}.txt"),
                  "wb") as fh:
            fh.write(data)
    sha, b64z = PAYLOAD["aggregate"]
    agg_data = zlib.decompress(base64.b64decode(b64z))
    if hashlib.sha256(agg_data).hexdigest() != sha:
        fail("aggregate.py checksum mismatch")
    agg_path = os.path.join(WORK, "aggregate.py")
    with open(agg_path, "wb") as fh:
        fh.write(agg_data)
    result_line("payload", {"corpus_ok": True, "aggregate_ok": True})

    # ---- pre-flight gate 1: imatrix presence (+ named fallback)
    bin_dir = BIN_DIR
    imatrix = os.path.join(bin_dir, "llama-imatrix.exe")
    bench = os.path.join(bin_dir, "llama-bench.exe")
    if not os.path.exists(imatrix):
        result_line("gate1", {"imatrix_missing": True,
                              "fallback": "download official b13721 zip"})
        try:
            zpath = os.path.join(WORK, "llama-b13721-vulkan.zip")
            urllib.request.urlretrieve(FALLBACK_URL, zpath)
            xdir = os.path.join(WORK, "llama-b13721")
            with zipfile.ZipFile(zpath) as zf:
                zf.extractall(xdir)
            found = None
            for root, _dirs, files in os.walk(xdir):
                if "llama-imatrix.exe" in files:
                    found = root
                    break
            if not found:
                fail("fallback zip downloaded but llama-imatrix.exe "
                     "not inside")
            bin_dir = found
            imatrix = os.path.join(bin_dir, "llama-imatrix.exe")
            bench = os.path.join(bin_dir, "llama-bench.exe")
        except SystemExit:
            raise
        except Exception as exc:
            fail(f"fallback download failed: {type(exc).__name__}: {exc}")
    RESULTS["bin_dir"] = bin_dir
    result_line("gate1", {"imatrix": imatrix, "exists": True})

    # ---- pre-flight gate 2: name-verified 9070 XT pin
    dev_all = list_devices(bench, None)
    RESULTS["devices_unpinned"] = [ln.strip() for ln in
                                   dev_all.splitlines() if ln.strip()]
    dev0 = list_devices(bench, "0")
    dev0_lines = [ln.strip() for ln in dev0.splitlines() if ln.strip()]
    RESULTS["devices_pin0"] = dev0_lines
    if not any("RX 9070 XT" in ln for ln in dev0_lines):
        fail("pin 0 does not name the RX 9070 XT: " + " | ".join(dev0_lines))
    result_line("gate2", {"pin0_names_9070xt": True})

    # ---- pre-flight gate 3: baseline (Q-tip down, VRAM/RAM recorded)
    base = {"llama_server": proc_present("llama-server.exe"),
            "llama_imatrix": proc_present("llama-imatrix.exe"),
            "lm_studio": proc_present("LM Studio.exe"),
            "ram_avail_gb": ram_avail_gb(),
            "devices_pin0": dev0_lines}
    RESULTS["baseline"] = base
    if base["llama_server"] or base["llama_imatrix"]:
        fail(f"baseline not clean: {base}")
    result_line("baseline", base)
    progress("baseline")

    # ---- one imatrix run per class
    env = dict(os.environ)
    env["GGML_VK_VISIBLE_DEVICES"] = "0"
    env["HF_HUB_OFFLINE"] = "1"
    ok_files = []
    for name in CLASSES:
        corpus = os.path.join(WORK, "corpus", f"class-{name}.txt")
        out = os.path.join(WORK, f"imatrix-{name}.gguf")
        if os.path.exists(out):
            os.remove(out)
        cmd = [imatrix, "-m", MODEL, "-f", corpus, "-o", out,
               "-ngl", "99", "--n-cpu-moe", "20", "-c", "8192",
               "-t", "8", "--output-format", "gguf"]
        t0 = time.time()
        rec = {"cmd": " ".join(cmd)}
        try:
            r = subprocess.run(cmd, capture_output=True, text=True,
                               timeout=1500, cwd=WORK, env=env)
            rec["exit_code"] = r.returncode
            tail = [ln for ln in (r.stdout + r.stderr).splitlines()
                    if ln.strip()]
            rec["output_tail"] = tail[-12:]
            m = re.findall(r"(\d[\d,]*)\s+tokens", r.stdout + r.stderr)
            rec["token_mentions"] = m[-3:] if m else []
        except subprocess.TimeoutExpired:
            rec["exit_code"] = "TIMEOUT"
            RESULTS["errors"].append(f"class {name}: imatrix timeout")
        rec["elapsed_s"] = round(time.time() - t0, 1)
        rec["out_exists"] = os.path.exists(out)
        rec["out_bytes"] = (os.path.getsize(out)
                            if rec["out_exists"] else None)
        RESULTS["classes"][name] = rec
        result_line("class", {"name": name, **{k: rec[k] for k in
                        ("exit_code", "elapsed_s", "out_exists",
                         "out_bytes")}})
        progress(f"class-{name}")
        if rec.get("exit_code") != 0 or not rec["out_exists"]:
            RESULTS["errors"].append(
                f"class {name}: imatrix failed (exit {rec.get('exit_code')})")
        else:
            ok_files.append(out)

    # ---- aggregate (tested tooling, bars live inside it)
    if ok_files:
        fwd = [p.replace("\\", "/") for p in ok_files]
        agg_json = os.path.join(WORK, "agg-results.json")
        r = subprocess.run([sys.executable, agg_path, *fwd,
                            "--json", agg_json],
                           capture_output=True, text=True, timeout=600,
                           cwd=WORK)
        RESULTS["aggregate_exit"] = r.returncode
        RESULTS["aggregate_stdout"] = r.stdout
        RESULTS["aggregate_stderr_tail"] = r.stderr.splitlines()[-8:]
        result_line("aggregate", {"exit": r.returncode})
        print(r.stdout, flush=True)
        if r.returncode != 0:
            RESULTS["errors"].append("aggregate.py exited nonzero")
        # ---- overall pooled read: counts summed across classes per
        # layer, then the plan's per-layer C, averaged over layers.
        try:
            sys.path.insert(0, WORK)
            import aggregate as agg
            pooled = {}
            valid = {}
            for p in ok_files:
                res = agg.analyse_file(p)
                valid[os.path.basename(p)] = {
                    "problems": res["problems"],
                    "c_0.25_perclass": (res["pooled_per_layer_mean"] or {}
                                        ).get("c_0.25")}
                tensors, _meta = agg.read_gguf_tensors(p)
                per_layer = {}
                for tname, (_dims, data) in tensors.items():
                    mm = agg._COUNTS_RE.match(tname)
                    if mm and mm.group(2) == "gate":
                        per_layer[int(mm.group(1))] = data
                for il, data in per_layer.items():
                    if il in pooled:
                        pooled[il] = [a + b for a, b in
                                      zip(pooled[il], data)]
                    else:
                        pooled[il] = list(data)
            mean_stats = agg._mean_layer_stats(pooled)
            overall = {"pooled_per_layer_mean": mean_stats,
                       "verdict": agg.verdict(mean_stats),
                       "per_file": valid}
            RESULTS["overall"] = overall
            result_line("overall", overall)
        except Exception as exc:
            RESULTS["errors"].append(
                f"overall pooling failed: {type(exc).__name__}: {exc}")
            result_line("overall_error", {"err": str(exc)})
    else:
        RESULTS["errors"].append("no class produced an imatrix file")
    progress("aggregate")

    # ---- release check: Q-tip down, nothing left, VRAM/RAM vs baseline
    time.sleep(5)
    rel = {"llama_server": proc_present("llama-server.exe"),
           "llama_imatrix": proc_present("llama-imatrix.exe"),
           "ram_avail_gb": ram_avail_gb(),
           "devices_pin0": [ln.strip() for ln in
                            list_devices(bench, "0").splitlines()
                            if ln.strip()]}
    RESULTS["release"] = rel
    result_line("release", rel)
    progress("release")

    write_results_file()
    if RESULTS["errors"]:
        print("=== HOT-EXPERT-HISTOGRAM DONE (status=failed) ===",
              flush=True)
        sys.exit(1)
    print("=== HOT-EXPERT-HISTOGRAM DONE (status=done) ===", flush=True)


main()
'''

body = TEMPLATE.replace("%%PAYLOAD%%", json.dumps(payload))
out = os.path.join(HERE, "job_body.py")
with open(out, "w", encoding="utf-8") as fh:
    fh.write(body)
print("wrote", out, len(body), "bytes")
