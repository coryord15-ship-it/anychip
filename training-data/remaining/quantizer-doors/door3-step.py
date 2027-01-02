#!/usr/bin/env python3
"""door3-step.py - one self-healing step of the Door 3 encode chain.
Run by a cron agent turn every ~30 min (fresh proxy token each run).
- If the PC agent is busy: print BUSY, exit.
- If idle: run a fast recon job (blocking) to read true per-shard remaining
  from the manifests on the PC, then launch the next chunk job DETACHED
  (fill_submit submit+wait in its own session) for the first shard with
  remaining>0, or the assembly job when the encode is complete.
- Prints exactly one status line: BUSY / SUBMITTED <name> / ASSEMBLY-LAUNCHED /
  COMPLETE / PAUSED-RAM / ACTION-NEEDED <why>.
State: door3-step-state.json (chunk counters, phase)."""
import json, os, re, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
STATE = os.path.join(HERE, "door3-step-state.json")
CHUNK_BODY = os.path.join(HERE, "resume-chunk-body.py")
RECON_BODY = os.path.join(HERE, "manifest-recon-body.py")
ASM_BODY = os.path.join(HERE, "door3-assemble-body.py")
ORDER = [7] + list(range(9, 24)) + list(range(0, 9))

def proxy():
    hp = os.environ.get("HTTPS_PROXY", "")
    return hp.rsplit(":", 1)[0] + ":3130" if hp else ""

def agent_status():
    p = proxy()
    if not p:
        return {}
    out = subprocess.run(["curl", "-s", "-x", p, "--max-time", "15",
                          "http://<tailscale-ip>:8799/status"],
                         capture_output=True, text=True).stdout
    try:
        return json.loads(out)
    except Exception:
        return {}

def load_state():
    if os.path.exists(STATE):
        return json.load(open(STATE))
    return {"chunks": {}, "phase": "encode", "assembly_launched": False}

def save_state(st):
    json.dump(st, open(STATE, "w"), indent=1)

def run_blocking(name, body, cfg, timeout_s, logname):
    logpath = os.path.join(HERE, logname)
    with open(logpath, "a") as lf:
        lf.write(f"\n##### SUBMIT {name} cfg={cfg} #####\n"); lf.flush()
        r = subprocess.run([sys.executable, os.path.join(HERE, "fill_submit.py"),
                            name, body, json.dumps(cfg), str(timeout_s), "7200", name],
                           stdout=lf, stderr=subprocess.STDOUT)
    return r.returncode, open(logpath).read()

def launch_detached(name, body, cfg, timeout_s, logname):
    logpath = os.path.join(HERE, logname)
    lf = open(logpath, "a")
    lf.write(f"\n##### SUBMIT {name} cfg={cfg} (detached by stepper) #####\n"); lf.flush()
    subprocess.Popen([sys.executable, os.path.join(HERE, "fill_submit.py"),
                      name, body, json.dumps(cfg), str(timeout_s), "7200", name],
                     stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)

def main():
    st = agent_status()
    if not st:
        print("ACTION-NEEDED agent status unreachable from stepper")
        return
    if st.get("current_job") or st.get("queue"):
        print(f"BUSY current={st.get('current_job')}")
        return
    ram = (st.get("ram") or {}).get("avail_gb")
    if ram is not None and ram < 4.0:
        print(f"PAUSED-RAM avail={ram}")
        return
    state = load_state()
    if state["phase"] == "done":
        print("COMPLETE")
        return
    rc, txt = run_blocking("door3-recon", RECON_BODY, {}, 600, "recon.log")
    idx = txt.rfind('{"kind": "recon"')
    if idx < 0:
        print(f"ACTION-NEEDED recon failed rc={rc}")
        return
    try:
        data, _ = json.JSONDecoder().raw_decode(txt[idx:])
    except Exception:
        print("ACTION-NEEDED recon output unparseable")
        return
    shards = data["shards"]
    def rem(s):
        return shards.get(str(s), {}).get("remaining", 0)
    if state["phase"] == "encode":
        nxt = next((s for s in ORDER if rem(s) > 0), None)
        if nxt is None:
            state["phase"] = "assembly"
            save_state(state)
            print("ENCODE-DONE assembly next step")
            return
        n = state["chunks"].get(str(nxt), 0)
        state["chunks"][str(nxt)] = n + 1
        save_state(state)
        name = f"door3-resume-s{nxt}c{n}"
        launch_detached(name, CHUNK_BODY,
                        {"mode": "chunk", "shard": nxt, "nshards": 24, "budget_s": 5200},
                        7000, f"resume-shard{nxt}.log")
        print(f"SUBMITTED {name} remaining_tensors={rem(nxt)}")
        return
    if state["phase"] == "assembly":
        if data.get("shards", {}).get("assembled"):
            state["phase"] = "done"
            save_state(state)
            print("COMPLETE")
            return
        if not state.get("assembly_launched"):
            state["assembly_launched"] = True
            save_state(state)
            launch_detached("door3-assemble", ASM_BODY,
                            {"out": r"D:\our-exl3\doors\shadow\qwen4-door3-shadow-q8.gguf",
                             "prefix": "shadow", "tag": "door3-shadow tq3-3.07bpw", "dir": "shadow"},
                            3600, "build-assemble.log")
            print("ASSEMBLY-LAUNCHED")
            return
        print("ASSEMBLY-IN-FLIGHT-OR-FAILED assembled flag false after launch; will re-check")
        state["assembly_launched"] = False
        save_state(state)
        return

if __name__ == "__main__":
    main()
