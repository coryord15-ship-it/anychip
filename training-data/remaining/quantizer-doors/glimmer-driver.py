#!/usr/bin/env python3
"""glimmer-driver.py [nshards] [stage]
Chains the Glimmer encode on the PC via Joe Link, no idle gaps:
  bench       -> validates the shared codebook on Glimmer tensors (aborts if
                 any bench rel_l2 > 0.30), then passthrough, then shards
  passthrough -> passthrough job, then shards
  shards      -> shard rounds only (bench/passthrough already verified done)
Shard jobs are manifest-resumable; the 31-matrix holdout set is skipped by
the body. Stops after shards: assembly waits on the probe decision.
"""
import json, os, re, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
NSH = int(sys.argv[1]) if len(sys.argv) > 1 else 12
STAGE = sys.argv[2] if len(sys.argv) > 2 else "bench"
BODY = os.path.join(HERE, "glimmer-encode-body.py")

def say(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)

def run_fill(name, cfg, timeout_s, logname):
    logpath = os.path.join(HERE, logname)
    with open(logpath, "a") as lf:
        lf.write(f"\n##### SUBMIT {name} cfg={cfg} timeout={timeout_s} #####\n")
        lf.flush()
        r = subprocess.run([sys.executable, os.path.join(HERE, "fill_submit.py"),
                            name, BODY, json.dumps(cfg), str(timeout_s), "7200", name],
                           stdout=lf, stderr=subprocess.STDOUT)
    return r.returncode, open(logpath).read()

def main():
    if STAGE not in ("bench", "passthrough", "shards"):
        say(f"unknown stage {STAGE}")
        sys.exit(2)
    say(f"driver start: nshards={NSH} stage={STAGE}")
    if STAGE == "bench":
        rc, txt = run_fill("glimmer-bench", {"mode": "bench"}, 3600, "build-glimmer-bench.log")
        say(f"bench rc={rc}")
        bad = [float(x) for x in re.findall(r'"kind": "bench".*?"rel_l2": ([0-9.]+)', txt)]
        say(f"bench rel_l2 values: {bad}")
        if rc != 0 or not bad or max(bad) > 0.30:
            say("BUILD_ABORTED: bench failed or rel_l2 out of sane range")
            sys.exit(2)
    if STAGE in ("bench", "passthrough"):
        rc, _ = run_fill("glimmer-passthrough", {"mode": "passthrough"}, 3600, "build-glimmer-passthrough.log")
        say(f"passthrough rc={rc}")
        if rc != 0:
            say("BUILD_ABORTED: passthrough failed")
            sys.exit(2)
    done = set()
    for rnd in range(80):
        for s in range(NSH):
            if s in done:
                continue
            rc, txt = run_fill(f"glimmer-shard{s}", {"mode": "shard", "shard": s, "nshards": NSH},
                               7000, f"build-glimmer-shard{s}.log")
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
    say("SHARDS_COMPLETE: holdout set + assembly wait on the probe decision")
    sys.exit(0)

if __name__ == "__main__":
    main()
