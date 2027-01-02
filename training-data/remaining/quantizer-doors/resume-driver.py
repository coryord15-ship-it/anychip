#!/usr/bin/env python3
"""resume-driver.py - Door 3 encode resume (Dec 28, re-arm).
Chain: verify job (serial re-encode of two pair-written tensors, sha256
vs part files) -> per-shard chunk jobs (budget-capped, manifest-resume)
until every shard reports remaining=0 -> assembly job.
Serial config throughout (A/B verdict: pair 2-up did not beat serial).
Logs to resume-driver.log; samples agent /status between jobs."""
import json, os, re, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
LOG = os.path.join(HERE, "resume-driver.log")
BODY = os.path.join(HERE, "resume-chunk-body.py")
ASM_BODY = os.path.join(HERE, "door3-assemble-body.py")
NSH = 24
ORDER = [7] + list(range(9, 24)) + list(range(0, 9))

def say(m):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {m}"
    print(line, flush=True)
    with open(LOG, "a") as f:
        f.write(line + "\n")

def agent_status():
    proxy = subprocess.run(['bash', '-c', 'echo "${HTTPS_PROXY%:*}:3130"'],
                           capture_output=True, text=True).stdout.strip()
    out = subprocess.run(['curl', '-s', '-x', proxy, '--max-time', '15',
                          'http://<tailscale-ip>:8799/status'],
                         capture_output=True, text=True).stdout
    try:
        return json.loads(out)
    except Exception:
        return {}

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
    say("RESUME DRIVER START")
    st = agent_status()
    say(f"agent at start: current={st.get('current_job')} queue={st.get('queue')} ram_avail={(st.get('ram') or {}).get('avail_gb')}")
    # 1) verify pair-written parts against serial re-encode
    rc, txt = run_fill("door3-verify", {"mode": "verify",
                       "verify_names": ["blk.5.ffn_up_exps.weight", "blk.10.ssm_out.weight"]},
                       2400, "resume-verify.log")
    matches = re.findall(r'"kind": "verify".*?"match": (true|false)', txt)
    say(f"verify rc={rc} matches={matches}")
    if rc != 0 or matches != ["true", "true"]:
        say("VERIFY_FAILED - pair-written parts do not match serial re-encode; STOPPING for report")
        sys.exit(3)
    say("VERIFY_OK - pair parts byte-identical to serial encode; proceeding serial")
    # 2) chunk every shard to zero remaining
    for s in ORDER:
        chunk = 0
        while True:
            st = agent_status()
            ram = (st.get('ram') or {})
            say(f"shard {s} chunk {chunk}: ram_avail={ram.get('avail_gb')} load_pct={ram.get('load_pct')}")
            if ram.get('avail_gb') is not None and ram['avail_gb'] < 4.0:
                say(f"RAM_GUARDRAIL avail={ram['avail_gb']} GB under 4 - pausing 300s")
                time.sleep(300)
                continue
            rc, txt = run_fill(f"door3-resume-s{s}c{chunk}",
                               {"mode": "chunk", "shard": s, "nshards": NSH, "budget_s": 5200},
                               7000, f"resume-shard{s}.log")
            m = re.findall(r'"kind": "chunk_done".*?"remaining": (\d+), "remaining_params": (\d+)', txt)
            if not m:
                say(f"shard {s} chunk {chunk}: rc={rc} NO chunk_done line - retrying after 120s")
                time.sleep(120)
                chunk += 1
                if chunk > 40:
                    say(f"BUILD_STUCK shard {s}")
                    sys.exit(2)
                continue
            rem, remp = int(m[-1][0]), int(m[-1][1])
            say(f"shard {s} chunk {chunk}: rc={rc} remaining={rem} ({remp} params)")
            chunk += 1
            if rem == 0:
                break
            if chunk > 40:
                say(f"BUILD_STUCK shard {s} after 40 chunks")
                sys.exit(2)
    say("ENCODE_COMPLETE - all 24 shards at remaining=0")
    # 3) assembly
    rc, txt = run_fill("door3-assemble",
                       {"out": r"D:\our-exl3\doors\shadow\qwen4-door3-shadow-q8.gguf",
                        "prefix": "shadow", "tag": "door3-shadow tq3-3.07bpw", "dir": "shadow"},
                       3600, "build-assemble.log", body=ASM_BODY)
    am = re.findall(r'"kind": "assembled".*', txt)
    say(f"assemble rc={rc} {am[-1] if am else 'NO assembled line'}")
    say("ASSEMBLE_DONE" if rc == 0 else "ASSEMBLE_FAILED")
    sys.exit(0 if rc == 0 else 1)

if __name__ == "__main__":
    main()
