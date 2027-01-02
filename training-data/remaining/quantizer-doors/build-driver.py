#!/usr/bin/env python3
"""build-driver.py <nshards> [out_gguf] [dir] [tag]
Drives the Door 3 / mixed shadow build on the PC via Joe Link:
  1. passthrough job (non-recipe tensors -> parts + manifest-pass.json)
  2. shard jobs round-robin until every shard reports 0 tensors to do
     (manifest-resumable; a killed/failed shard is simply resubmitted)
  3. assemble job -> final GGUF
Sequential submissions only (one PC job at a time; wait_submit also
waits for agent idle). Logs per job under this folder."""
import json, os, re, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
NSH = int(sys.argv[1])
OUT = sys.argv[2] if len(sys.argv) > 2 else r"D:\our-exl3\doors\shadow\qwen4-door3-shadow-q8.gguf"
DIR = sys.argv[3] if len(sys.argv) > 3 else "shadow"
TAG = sys.argv[4] if len(sys.argv) > 4 else "door3-shadow tq3-3.07bpw"
BODY = os.path.join(HERE, "door3-build-body.py")
ASM_BODY = os.path.join(HERE, "door3-assemble-body.py")

def say(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)

def run_fill(name, cfg, timeout_s, logname, body=None):
    logpath = os.path.join(HERE, logname)
    with open(logpath, "a") as lf:
        lf.write(f"\n##### SUBMIT {name} cfg={cfg} timeout={timeout_s} #####\n")
        lf.flush()
        r = subprocess.run([sys.executable, os.path.join(HERE, "fill_submit.py"),
                            name, body or BODY, json.dumps(cfg), str(timeout_s), "7200", name],
                           stdout=lf, stderr=subprocess.STDOUT)
    return r.returncode, open(logpath).read()

def main():
    rc, _ = run_fill("door3-passthrough", {"mode": "passthrough"}, 3600, "build-passthrough.log")
    say(f"passthrough rc={rc}")
    done = set()
    for rnd in range(60):
        for s in range(NSH):
            if s in done:
                continue
            rc, txt = run_fill(f"door3-shard{s}", {"mode": "shard", "shard": s, "nshards": NSH},
                               7000, f"build-shard{s}.log")
            m = re.findall(rf"shard {s}/{NSH}: (\d+) tensors to do", txt)
            last = int(m[-1]) if m else -1
            say(f"shard {s} round {rnd}: rc={rc} todo_at_start={last}")
            if last == 0:
                done.add(s)
        say(f"round {rnd} complete: {len(done)}/{NSH} shards done")
        if len(done) == NSH:
            break
    if len(done) != NSH:
        say("BUILD_STUCK: shards incomplete after max rounds")
        sys.exit(2)
    rc, _ = run_fill("door3-assemble", {"out": OUT, "prefix": DIR, "tag": TAG, "dir": DIR},
                     3600, "build-assemble.log", body=ASM_BODY)
    say(f"assemble rc={rc}")
    say("BUILD_COMPLETE" if rc == 0 else "BUILD_ASSEMBLE_FAILED")
    sys.exit(0 if rc == 0 else 1)

if __name__ == "__main__":
    main()
