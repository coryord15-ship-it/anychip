#!/usr/bin/env python3
"""glimmer-driver2.py — stage 2 of the Glimmer run: holdout probes, ruling,
holdout finalize, assembly. Chains PC jobs with no idle gaps.

Design + ruling rule are recorded in RUNLOG-glimmer.md BEFORE any probe ran:
  probe  = baseline Q4_K_M with one holdout tensor swapped to its recipe form,
           perplexity on calib-text.txt (Moby Dick ch.1 opening, NOT the
           held-out grading text), same binary/settings as grading minus text.
  ruling = protect (carry Q8-of-original) every holdout whose solo damage is
           >= +2.0% relative PPL, granted in damage order while the protected
           total keeps the eligible-weight average <= 3.20 bpw
           (P <= (3.20-3.067)/(8-3.067) * 26,508,558,336 ~= 714.7M params).
Resumable: probe results persist in glimmer-probe-results.json; completed
probes are skipped on restart; the probe body caches encodings on the PC.
"""
import base64, json, os, re, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
PROBE_BODY = os.path.join(HERE, "glimmer-probe-body.py")
HOLD_BODY = os.path.join(HERE, "glimmer-holdout-body.py")
ASM_BODY = os.path.join(HERE, "glimmer-assemble-body.py")
RESULTS = os.path.join(HERE, "glimmer-probe-results.json")
TEXT_B64 = base64.b64encode(open(os.path.join(HERE, "calib-text.txt"), "rb").read()).decode()

ELIGIBLE = 26_508_558_336
RECIPE_BPW = 3.067
PROTECT_BPW = 8.0
AVG_CAP = 3.20
P_MAX = int((AVG_CAP - RECIPE_BPW) / (PROTECT_BPW - RECIPE_BPW) * ELIGIBLE)
DAMAGE_BAR = 0.02

def say(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)

def run_fill(name, body, cfg, timeout_s, logname):
    logpath = os.path.join(HERE, logname)
    with open(logpath, "a") as lf:
        lf.write(f"\n##### SUBMIT {name} cfg_keys={sorted(cfg.keys())} timeout={timeout_s} #####\n")
        lf.flush()
        r = subprocess.run([sys.executable, os.path.join(HERE, "fill_submit.py"),
                            name, body, json.dumps(cfg), str(timeout_s), "7200", name],
                           stdout=lf, stderr=subprocess.STDOUT)
    return r.returncode, open(logpath).read()

def results_of(txt, kind):
    out = []
    for line in txt.splitlines():
        i = line.find("RESULT ")
        if i >= 0:
            try:
                d = json.loads(line[i + 7:])
            except Exception:
                continue
            if d.get("kind") == kind:
                out.append(d)
    return out

def main():
    say(f"driver2 start: P_MAX={P_MAX:,} damage_bar={DAMAGE_BAR}")
    state = {"probes": {}}
    if os.path.exists(RESULTS):
        state = json.load(open(RESULTS))

    rc, txt = run_fill("glimmer-holdlist", PROBE_BODY, {"mode": "list"}, 1200, "build-glimmer-holdlist.log")
    hl = results_of(txt, "holdouts")
    if rc != 0 or not hl:
        say("STAGE2_ABORTED: holdlist failed")
        sys.exit(2)
    items = hl[-1]["items"]
    say(f"holdouts: {len(items)}")

    if state.get("background_ppl") is None:
        rc, txt = run_fill("glimmer-background", PROBE_BODY,
                           {"mode": "background", "text_b64": TEXT_B64}, 3600, "build-glimmer-background.log")
        bg = results_of(txt, "background")
        if rc != 0 or not bg or bg[-1].get("ppl") is None:
            say("STAGE2_ABORTED: background ppl failed")
            sys.exit(2)
        state["background_ppl"] = bg[-1]["ppl"]
        json.dump(state, open(RESULTS, "w"), indent=1)
    bg = state["background_ppl"]
    say(f"background ppl (calib): {bg}")

    for it in sorted(items, key=lambda x: x["params"]):
        nm = it["name"]
        if nm in state["probes"] and state["probes"][nm].get("ppl") is not None:
            say(f"probe {nm}: cached ppl={state['probes'][nm]['ppl']}")
            continue
        rc, txt = run_fill(f"glimmer-probe-{nm.replace('.', '_')[:40]}", PROBE_BODY,
                           {"mode": "probe", "name": nm, "text_b64": TEXT_B64}, 7000,
                           "build-glimmer-probes.log")
        pr = results_of(txt, "probe")
        if rc != 0 or not pr or pr[-1].get("ppl") is None:
            say(f"STAGE2_ABORTED: probe failed for {nm}")
            sys.exit(2)
        d = pr[-1]
        d["delta_rel"] = (d["ppl"] - bg) / bg
        state["probes"][nm] = d
        json.dump(state, open(RESULTS, "w"), indent=1)
        say(f"probe {nm}: ppl={d['ppl']} delta={d['delta_rel']:+.4f} rel_l2={d['rel_l2']:.5f}")

    ranked = sorted(state["probes"].values(), key=lambda d: -d["delta_rel"])
    protect, p_used = [], 0
    for d in ranked:
        if d["delta_rel"] >= DAMAGE_BAR and p_used + d["params"] <= P_MAX:
            protect.append(d["name"]); p_used += d["params"]
    r_params = ELIGIBLE - p_used
    avg = (RECIPE_BPW * r_params + PROTECT_BPW * p_used) / ELIGIBLE
    ruling = {"background_ppl": bg, "protect": protect, "protected_params": p_used,
              "avg_bpw": round(avg, 4),
              "table": [{"name": d["name"], "ppl": d["ppl"], "delta_rel": round(d["delta_rel"], 4),
                         "rel_l2": d["rel_l2"], "params": d["params"],
                         "protected": d["name"] in protect} for d in ranked]}
    json.dump(ruling, open(os.path.join(HERE, "glimmer-ruling.json"), "w"), indent=1)
    say(f"RULING: protect={protect} protected_params={p_used:,} avg_bpw={avg:.4f}")

    rc, txt = run_fill("glimmer-holdout", HOLD_BODY, {"protect": protect}, 3600, "build-glimmer-holdout.log")
    if rc != 0 or not results_of(txt, "holdout_manifest"):
        say("STAGE2_ABORTED: holdout finalize failed")
        sys.exit(2)
    rc, txt = run_fill("glimmer-assemble", ASM_BODY,
                       {"out": r"D:\our-exl3\doors\glimmer\glimmer-shadow-q8.gguf",
                        "tag": "(door3-recipe mixed)"}, 3600, "build-glimmer-assemble.log")
    asm = results_of(txt, "assembled")
    spot = results_of(txt, "spotcheck")
    if rc != 0 or not asm:
        say("STAGE2_ABORTED: assembly failed")
        sys.exit(2)
    say(f"ASSEMBLED: {asm[-1]}")
    if spot:
        say(f"SPOTCHECK: {spot[-1]}")
    say("STAGE2_COMPLETE")
    sys.exit(0)

if __name__ == "__main__":
    main()
