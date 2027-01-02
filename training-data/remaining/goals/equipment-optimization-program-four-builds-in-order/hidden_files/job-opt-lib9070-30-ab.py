#!/usr/bin/env python3
import json, os, re, statistics, subprocess, time
os.nice(10); os.environ.setdefault("OMP_NUM_THREADS","8")
def out(s=""): print(s, flush=True)
def hb(m=""): out(f"[hb] {time.strftime('%H:%M:%S')} {m}")
def run(cmd, timeout=600, env=None):
    e=dict(os.environ); e.update(env or {})
    try:
        r=subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, env=e)
        return r.returncode, (r.stdout or "")+(r.stderr or "")
    except Exception as ex: return -1, str(ex)
def flip(idx, state, note):
    p="~/joe-link/opt-lib9070-phases.json"
    try:
        d=json.load(open(p)); d["items"][idx]["state"]=state; d["items"][idx]["note"]=note
        d["updated"]=time.strftime("%Y-%m-%dT%H:%M:%S"); json.dump(d, open(p,"w"), indent=1); out(f"FLIP OK [{idx}] {state}")
    except Exception as ex: out(f"FLIP FAIL {ex}")
flip(4,"done","GRADE PASS: all 16 winner shapes + control + 3 spot non-winners at FP16 tolerance vs FP64 anchor (maxAbs 7.8e-03..3.1e-02 = 1-2 FP16 ulp at output scale), nan=0 everywhere; identical-input stock parity confirmed (e.g. 1024@2048 maxAbs 1.570e-02 both, control identical 2.630e-02).")
flip(5,"running","Same-session interleaved A/B running: stock vs stock+override vs our baked build, picks + clocks logged.")
rc,o=run("rocm-smi --showmeminfo vram | grep -i 'Used Memory' | head -4; pgrep -a -f llama-server | head -2; sudo -n rocm-smi -d 0 --setperflevel high 2>&1 | head -2; rocm-smi -d 0 --showperflevel 2>/dev/null | head -3")
out("PRE "+o.replace("\n"," | ")[:600])
SLOG="~/opt-lib9070-ab-sampler.log"
run(f"rm -f {SLOG}")
sampler=subprocess.Popen(["bash","-c",f"while true; do echo \"=== $(date +%s)\"; rocm-smi --showclocks --showpower --showtemp 2>/dev/null; sleep 2; done >> {SLOG}"])
ARMS={
 "stock": {"TENSILE_AUTO_GSU_ALGO":"1"},
 "override": {"TENSILE_AUTO_GSU_ALGO":"1","HIPBLASLT_TENSILE_LIBPATH":"~/hipblaslt-override/library"},
 "ours": {"TENSILE_AUTO_GSU_ALGO":"1","LD_LIBRARY_PATH":"~/hipblaslt-gfx1201-install/lib"},
}
def once(args, arm):
    rc,o=run(f"~/ltbench1201 bench {args} 20 2>/dev/null | grep -E 'PICK|BENCH'", env=ARMS[arm])
    mid=re.search(r"PICK id=([0-9a-f]+)", o); mtf=re.search(r"TF=([0-9.]+)", o)
    return (mid.group(1)[:8] if mid else None, float(mtf.group(1)) if mtf else None)
SHAPES=["1024 2048 2048 N","256 4096 4096 N","1024 4096 4096 N","1024 2048 2048 T","512 4096 4096 T",
        "2048 4096 4096 N","3712 2048 2048 N","128 2048 2048 N","512 2048 2048 N","640 2048 2048 N",
        "768 2048 2048 N","896 2048 2048 N","128 4096 4096 N","640 4096 4096 N","768 4096 4096 N",
        "896 4096 4096 N","256 2048 2048 N"]
RESULTS={}
REPS=6
for s in SHAPES:
    hb("ab "+s)
    data={a:{"ids":[],"tf":[]} for a in ARMS}
    for r in range(REPS):
        order=["stock","override","ours"] if r%2==0 else ["ours","override","stock"]
        for arm in order:
            i,t=once(s, arm)
            data[arm]["ids"].append(i); data[arm]["tf"].append(t)
    med={a:(statistics.median([x for x in data[a]["tf"] if x]) if any(data[a]["tf"]) else None) for a in ARMS}
    ids={a:sorted(set(x for x in data[a]["ids"] if x)) for a in ARMS}
    RESULTS[s]={"medians":med,"ids":ids,"raw":{a:data[a]["tf"] for a in ARMS}}
    out(f"AB {s}: stock={med['stock']} {ids['stock']} | override={med['override']} {ids['override']} | ours={med['ours']} {ids['ours']}")
sampler.terminate()
rc,o=run(f"cat {SLOG}")
sclk=[int(x) for x in re.findall(r"sclk clock level: \d+ \((\d+)Mhz\)", o)]
pwr=[float(x) for x in re.findall(r"Average Graphics Package Power \(W\): ([0-9.]+)", o)]
tmp=[float(x) for x in re.findall(r"Temperature \(Sensor edge\) \(C\): ([0-9.]+)", o)]
tele={"sclk_mhz_mean": round(statistics.mean(sclk),0) if sclk else None, "sclk_mhz_max": max(sclk) if sclk else None,
      "power_w_mean": round(statistics.mean(pwr),1) if pwr else None, "power_w_max": max(pwr) if pwr else None,
      "temp_c_max": max(tmp) if tmp else None, "samples": len(sclk)}
out("TELEMETRY "+json.dumps(tele))
json.dump({"shapes":RESULTS,"telemetry":tele}, open("~/opt-lib9070-ab.json","w"), indent=1)
out("AB SAVED ~/opt-lib9070-ab.json")
run("sudo -n rocm-smi -d 0 --setperflevel auto 2>&1 | head -2")
out("[done] opt-lib9070-30-ab")
