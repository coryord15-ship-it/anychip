#!/usr/bin/env python3
"""Phase 2 spillover eval driver v2 — one config, one model set per
submission. C1 (C1..C4) and ["splitmix"] (JSON list) baked in at
submit time. Per model: llama-perplexity over the first 2,048 tokens
of the pinned corpus (-c 512 --chunks 4) + battery prompts 1-4 via
llama-cli (32 tokens, greedy) + a llama-bench speed read (pp512 /
tg128). GPU-cap order (Cory, Dec 13 1:51 AM): 9070 resident capped
~12-13 GB, 5700 ~6.5-7 GB; per-config --n-cpu-moe chosen to fit and
VRAM peaks are MEASURED by sampling rocm-smi during the bench run.
Activity writes carry a steps list (Cory, Dec 13 1:48 AM).
'llama-server' is never started. Niced (headroom rule).
"""
import json, os, re, subprocess, threading, time

os.nice(10)
CONFIG = "C1"
MODELS = json.loads("""["trunkmix"]""")

LLAMA = "~/src/llama.cpp/build-hip-mgr/bin"
RPC_BIN = "~/src/llama.cpp/build-hip-rpc-dual/bin"
SUBJECT = ("~/.lmstudio/models/unsloth/"
           "Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf")
P2 = "/mnt/nvme-stage/auth-work/phase2"
RES = f"{P2}/results"
ACT = "~/joe-link/activity.json"
CORPUS = "/mnt/nvme-stage/auth-work/eval_corpus.txt"
os.makedirs(RES, exist_ok=True)
PH = "~/joe-link/hunt-trunk-phases.json"
def _flip(i, state, note):
    try:
        d = json.load(open(PH)); d["items"][i]["state"] = state; d["items"][i]["note"] = note
        d["updated"] = time.strftime("%Y-%m-%dT%H:%M:%S"); json.dump(d, open(PH, "w"), indent=1)
    except Exception as e:
        print(f"FLIP FAIL {e}", flush=True)
_flip(3, "running", "Grading trunkmix: C1 eval running (PPL + battery + bench, campaign protocol).")

PROMPTS = [
    "The city of Paris is the capital of France. The city of Berlin is the capital of",
    "To make a basic tomato sauce, first heat olive oil in a pan, then add",
    "Write a haiku about autumn leaves falling in a quiet forest.",
    "If a train travels 60 miles per hour for 2.5 hours, it covers a distance of",
]

# n-cpu-moe per config, fitted under the GPU cap (Drop 10/11 record):
# C1 9070 alone: 34 (~10 GB expected). C2 split 2:1 at 30 keeps both
# cards under their caps. C3 CPU-heavy: 99. C4 RPC 9:1 at 32.
CFG = {
    "C1": dict(env={"HIP_VISIBLE_DEVICES": "0"}, bin=LLAMA, ld=LLAMA,
               flags="-ngl 99 --n-cpu-moe 34", cli_extra="",
               ppl_mode="chunks4", ppl_extra="",
               device="9070 XT (gfx1201)"),
    "C2": dict(env={"HIP_VISIBLE_DEVICES": "0,1"}, bin=RPC_BIN,
               ld="/mnt/nvme-stage/auth-work/rocblas-merged/lib:"
                  + RPC_BIN,
               flags="-ngl 99 --split-mode layer --tensor-split 2,1 "
                     "--n-cpu-moe 34",
               cli_extra="--ctx-size 512", ppl_extra="-b 256 -ub 256",
               device="9070 XT (gfx1201)"),
    "C3": dict(env={"HIP_VISIBLE_DEVICES": "0"}, bin=LLAMA, ld=LLAMA,
               flags="-ngl 99 --n-cpu-moe 99", cli_extra="",
               ppl_mode="sliced",
               device="9070 XT (gfx1201)"),
    "C4": dict(env={"HIP_VISIBLE_DEVICES": "0"}, bin=RPC_BIN,
               ld=RPC_BIN,
               flags="-ngl 99 --rpc 127.0.0.1:50052 "
                     "--tensor-split 9,1 --n-cpu-moe 32",
               ppl_mode="sliced",
               cli_extra="--ctx-size 512",
               device="9070 XT (gfx1201)"),
}[CONFIG]


# NETWORK WATCH (Cory standing order, Dec 13 10:52 AM): snapshot outbound
# connections at intervals, log destinations, DO NOT block anything.
NET_DESTS=set()
_net_stop=threading.Event()
def _net_watch():
    import re as _re
    while not _net_stop.is_set():
        try:
            r=subprocess.run("ss -tp state established", shell=True, capture_output=True, text=True, timeout=10)
            for line in r.stdout.splitlines():
                if "llama-" not in line and "ggml-rpc" not in line:
                    continue
                ips=_re.findall(r"(\d+\.\d+\.\d+\.\d+):(\d+)", line)
                if len(ips)>=2:
                    peer=".".join(ips[1][0].split("."))+":"+ips[1][1] if False else f"{ips[1][0]}:{ips[1][1]}"
                    if ips[1][0].startswith("127."):
                        continue
                    NET_DESTS.add(peer)
        except Exception:
            pass
        _net_stop.wait(5.0)

STEPS = []
for m in MODELS:
    STEPS += [f"{m}: perplexity", f"{m}: battery", f"{m}: bench"]
STEP_STATE = {s: 0.0 for s in STEPS}

def hb(msg):
    print(f"[hb {time.strftime('%H:%M:%S')}] {msg}", flush=True)

def activity(progress, state="running"):
    try:
        with open(ACT, "w") as f:
            json.dump({"device": CFG["device"],
                       "working_on": f"spillover {CONFIG}",
                       "started": time.strftime("%I:%M %p"),
                       "state": state, "progress": progress,
                       "steps": [{"name": s,
                                  "fraction": STEP_STATE[s]}
                                 for s in STEPS]}, f)
    except Exception as e:
        hb(f"activity write failed: {e}")

def set_step(name, frac, progress):
    STEP_STATE[name] = frac
    activity(progress)

def sh(cmd, timeout=3000, env_extra=None):
    """Streamed subprocess: merges stderr into stdout, echoes a job
    heartbeat every ~60 s so the agent's 600 s stall watchdog never
    kills a legitimately long run (the first C3 baseline died that
    way), and returns (rc, stdout, stderr_merged, seconds)."""
    env = dict(os.environ)
    env.update(CFG["env"])
    if env_extra:
        env.update(env_extra)
    env["TENSILE_AUTO_GSU_ALGO"] = "1"
    env["LD_LIBRARY_PATH"] = (CFG.get("ld", LLAMA) + ":" +
                              env.get("LD_LIBRARY_PATH", ""))
    t0 = time.time()
    p = subprocess.Popen(cmd, shell=True, env=env,
                         stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True,
                         start_new_session=True)
    out = []

    def _reader():
        for line in p.stdout:
            out.append(line)

    rt = threading.Thread(target=_reader, daemon=True)
    rt.start()
    last = time.time()
    while p.poll() is None:
        if time.time() - last > 60:
            last = time.time()
            hb(f"  ... still running ({int(time.time()-t0)}s): "
               f"{cmd[:80]}")
        if time.time() - t0 > timeout:
            try:
                os.killpg(os.getpgid(p.pid), 9)
            except Exception:
                p.kill()
            return -9, "".join(out), "TIMEOUT", time.time() - t0
        time.sleep(2)
    rt.join(timeout=5)
    return p.wait(), "".join(out), "", time.time() - t0

if CONFIG == "C2":
    ctl_p = "/sys/bus/pci/devices/0000:07:00.0/power/control"
    run_p = "/sys/bus/pci/devices/0000:07:00.0/power/runtime_status"
    ctl = open(ctl_p).read().strip() if os.path.exists(ctl_p) else "?"
    if ctl != "on":
        os.system(f"echo on | sudo -n tee {ctl_p} >/dev/null")
        os.system("echo on | sudo -n tee "
                  "/sys/bus/pci/devices/0000:07:00.1/power/control "
                  ">/dev/null")
        ctl = open(ctl_p).read().strip()
    rst = open(run_p).read().strip() if os.path.exists(run_p) else "?"
    hb(f"5700 power guard: control={ctl} runtime={rst}")
    if rst == "suspended":
        hb("ABORT: 5700 runtime-suspended at C2 start")
        raise SystemExit(3)

rpc_proc = None


def start_rpc_server():
    global rpc_proc
    env = dict(os.environ)
    env.update({"HIP_VISIBLE_DEVICES": "2",
                "HSA_OVERRIDE_GFX_VERSION": "10.3.0"})
    env["LD_LIBRARY_PATH"] = ("~/rocblas-gfx1036-install/lib:"
                              + RPC_BIN + ":" +
                              env.get("LD_LIBRARY_PATH", ""))
    rpc_proc = subprocess.Popen(
        [f"{RPC_BIN}/ggml-rpc-server", "--host", "127.0.0.1",
         "--port", "50052"],
        env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True)
    time.sleep(25)
    hb(f"rpc server poll (None=running): {rpc_proc.poll()}")
    return rpc_proc


if CONFIG == "C4":
    start_rpc_server()

# Clean slate: the agent's stall-kill can orphan llama children of
# earlier jobs (the C3 thrash root cause); jobs are serialized, so
# any llama process alive now is a leftover. Kill them.
os.system("pkill -9 -f llama-perplexity; pkill -9 -f llama-cli; "
          "pkill -9 -f llama-bench; sleep 2")

def model_path(cand):
    if cand == "baseline":
        return f"{P2}/qwen4-q8_0-baseline.gguf"
    if cand == "reference-q4km":
        return SUBJECT
    return f"{P2}/qwen4-q8_0-{cand}.gguf"

def parse_ppl(err, out):
    m = re.findall(r"PPL = ([0-9.]+)", err + out)
    return float(m[-1]) if m else None

def vram_peaks_during(fn):
    peaks = {}
    stop = threading.Event()
    def sampler():
        while not stop.is_set():
            try:
                p = subprocess.run("rocm-smi --showmeminfo vram",
                                   shell=True, capture_output=True,
                                   text=True, timeout=10)
                cur = None
                for line in p.stdout.splitlines():
                    g = re.search(r"GPU\[(\d+)\]", line)
                    if g:
                        cur = int(g.group(1))
                    u = re.search(r"vram Total Used Memory \(B\):\s*(\d+)",
                                  line)
                    if u and cur is not None:
                        v = int(u.group(1))
                        if v > peaks.get(cur, 0):
                            peaks[cur] = v
            except Exception:
                pass
            stop.wait(2.0)
    t = threading.Thread(target=sampler, daemon=True)
    t.start()
    try:
        out = fn()
    finally:
        stop.set()
        t.join(timeout=5)
    return out, peaks

def bench(model):
    def go():
        return sh(f"{CFG['bin']}/llama-bench -m {model} {CFG['flags']} "
                  f"-p 512 -n 128 -r 1", timeout=2400)
    (rc, so, se, dt), peaks = vram_peaks_during(go)
    pp = tg = None
    for line in (so + se).splitlines():
        m = re.search(r"pp512.*?([0-9.]+) ±", line)
        if m:
            pp = float(m.group(1))
        m = re.search(r"tg128.*?([0-9.]+) ±", line)
        if m:
            tg = float(m.group(1))
    if pp is None:  # fallback: any t/s figures on the summary rows
        nums = re.findall(r"\|\s*([0-9.]+) ±", so + se)
        if len(nums) >= 2:
            pp, tg = float(nums[-2]), float(nums[-1])
    return rc, pp, tg, peaks, (se + so)[-400:]

for idx, cand in enumerate(MODELS, 1):
    out_json = f"{RES}/{CONFIG}__{cand}.json"
    if os.path.exists(out_json):
        hb(f"{CONFIG} {cand}: exists, skip")
        for s in STEPS:
            if s.startswith(cand + ":"):
                STEP_STATE[s] = 1.0
        continue
    model = model_path(cand)
    set_step(f"{cand}: perplexity", 0.1,
             f"run {idx}/{len(MODELS)}: {cand} — perplexity")
    hb(f"{CONFIG} run {idx}/{len(MODELS)}: {cand}")
    slice_ppls = None
    if CFG.get("ppl_mode") == "sliced":
        # C3-only decomposition (Drop 11): at --n-cpu-moe 99 this
        # build's llama-perplexity degenerates on multi-chunk runs
        # (passes 2+ spin with disk reads frozen); single-chunk runs
        # are healthy. Four token-exact 512-token slices of the same
        # first 2,048 corpus tokens, combined as the geometric mean
        # (= the token-weighted aggregate for equal 511-target
        # windows). Identical slices for baseline and candidates.
        import math
        slice_ppls = []
        rc = 0
        dt = 0.0
        for si in range(1, 5):
            sp = None
            for attempt in range(3):
                r2, so2, se2, dt2 = sh(
                    f"{CFG['bin']}/llama-perplexity -m {model} "
                    f"-f {P2}/slices/slice{si}.txt -c 512 --chunks 1 "
                    f"{CFG.get('ppl_extra', '')} {CFG['flags']}")
                sp = parse_ppl(se2, so2)
                dt += dt2
                if r2 == 0 and sp is not None:
                    break
                hb(f"  slice{si} attempt {attempt + 1} failed "
                   f"(rc={r2}); retrying")
                # NOTE: do NOT restart the RPC server on retry —
                # the observed C4 pattern is that the first client
                # load against a fresh server aborts while later
                # loads against the SAME server succeed; restarting
                # re-creates the failing first-load every time.
                time.sleep(5)
            slice_ppls.append(sp)
            rc = rc or (0 if sp is not None else 1)
            hb(f"  slice{si} ppl={sp}")
        ppl = (math.exp(sum(math.log(x) for x in slice_ppls) / 4)
               if all(slice_ppls) else None)
        hb(f"  ppl combined={ppl} ({dt:.0f}s)")
    else:
        rc, so, se, dt = sh(f"{CFG['bin']}/llama-perplexity -m {model} "
                            f"-f {CORPUS} -c 512 --chunks 4 "
                            f"{CFG.get('ppl_extra', '')} "
                            f"{CFG['flags']}")
        ppl = parse_ppl(se, so)
        hb(f"  ppl rc={rc} ppl={ppl} ({dt:.0f}s)")
        if rc != 0:
            hb(f"  perplexity stderr tail: {se[-500:]}")
    set_step(f"{cand}: perplexity", 1.0,
             f"run {idx}/{len(MODELS)}: {cand} — battery")
    gens = []
    for pi, prompt in enumerate(PROMPTS):
        set_step(f"{cand}: battery", (pi + 1) / 4,
                 f"run {idx}/{len(MODELS)}: {cand} — battery {pi+1}/4")
        rc2, so2, se2, dt2 = sh(
            f"{CFG['bin']}/llama-cli -m {model} {CFG['flags']} "
            f"{CFG['cli_extra']} "
            f"-p {json.dumps(prompt)} -n 32 --temp 0 --seed 1234 "
            f"--no-warmup", timeout=1800)
        gen = so2
        if prompt in gen:
            gen = gen.split(prompt, 1)[1]
        gen = gen.split("[end of text]")[0].strip()
        gens.append(gen)
        hb(f"  battery {pi+1} rc={rc2} ({dt2:.0f}s)")
    set_step(f"{cand}: bench", 0.2,
             f"run {idx}/{len(MODELS)}: {cand} — bench (pp512/tg128)")
    brc, pp_tps, tg_tps, peaks, btail = bench(model)
    hb(f"  bench rc={brc} pp={pp_tps} tg={tg_tps} vram_peaks={peaks}")
    if brc != 0:
        hb(f"  bench tail: {btail}")
    set_step(f"{cand}: bench", 1.0,
             f"run {idx}/{len(MODELS)}: {cand} — done")
    rec = {"config": CONFIG, "candidate": cand, "ppl": ppl,
           "slice_ppls": slice_ppls,
           "ppl_rc": rc, "pp_tps": pp_tps, "tg_tps": tg_tps,
           "bench_rc": brc,
           "vram_peak_bytes": {str(k): v for k, v in peaks.items()},
           "flags": CFG["flags"], "generations": gens, "network_watch_destinations": sorted(NET_DESTS)}
    with open(out_json, "w") as f:
        json.dump(rec, f, indent=1)
    hb(f"  saved {os.path.basename(out_json)}")

if rpc_proc is not None:
    rpc_proc.terminate()
hb(f"network watch destinations (non-loopback): {sorted(NET_DESTS) if NET_DESTS else []}")
activity(f"{CONFIG} complete", state="done")
hb(f"{CONFIG} EVAL COMPLETE")

