#!/usr/bin/env python3
"""
GFX1010 ONE-COMMAND VERIFICATION RUNNER
=======================================
Approved by the project owner Dec 12, 2026, 3:35 PM EST; commissioned when Stage 12
completed. Runs, against the CURRENT production install
(~/hipblaslt-gfx1010-install on the Linux box) and worktree state:

  [1] The Stage 9 FP16 proof suite, with the Stage 12 corrected probe
      harness (permanent ~/stage9-proof/probe_fp16.cpp; only change from
      the original is the bias[j] -> bias[i] reference term), staged per
      stage12 job59-B/B2 against a fresh copy of the production install
      with the fixed writer's proof-seed library swapped in.
  [2] The key write-census check from Stages 10-11 (census3 harness,
      source preserved verbatim from stage11 job18-census3.py): 64^3
      census GEMM into a zeroed 32 MiB sea; counts nonzero writes,
      containment window, address/value law, C-buffer writes.
  [3] FP32 control verification (Stage 3 standard): stage3 probe vs the
      production install, cross-graded vs CPU FP64; the five NT errors
      must reproduce Stage 3's recorded values exactly, NN must return
      NO_ALGO. (FP64 DD fault is the pre-existing Stage 3 BLOCKED,
      noted, not counted.)

Assembled entirely from preserved job scripts (stage12 job59, stage11
job18, stage3 probe). No new test logic, no new pass criteria.

USAGE (the one command, from a clone of this repo on the box):
  python3 gfx1010-runner/run_verification.py
The box agent endpoint is read from the ANYCHIP_BOX_AGENT environment
variable (e.g. http://<box-tailscale-ip>:8799) - it is configuration,
not code, and no live address is committed (Jan 1, 2027 fix: the file
previously carried a redacted placeholder address that could never
run, and a usage path from the old amd-tools layout).

It waits politely while the box agent is busy, submits ONE box job
(runner_job.py, beside this file), polls it, and prints ONE verdict
page. Full raw outputs stay on the box in ~/runner-work/.
"""
import json, os, re, sys, time, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
JOB = os.path.join(HERE, "runner_job.py")
BASE = os.environ.get("ANYCHIP_BOX_AGENT", "")
if not BASE:
    raise SystemExit(
        "ANYCHIP_BOX_AGENT is not set: point it at the box agent "
        "(e.g. http://<box-tailscale-ip>:8799) and re-run.")

if os.environ.get("HTTPS_PROXY"):
    proxy = os.environ["HTTPS_PROXY"].rsplit(":", 1)[0] + ":3130"
    os.environ["http_proxy"] = proxy
    os.environ["https_proxy"] = proxy


def api(path, data=None):
    req = urllib.request.Request(
        BASE + path,
        data=json.dumps(data).encode() if data is not None else None,
        headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=30).read().decode())


def wait_idle(max_wait=3600):
    t0 = time.time()
    while True:
        cur = api("/ping").get("current_job")
        if not cur:
            return
        if time.time() - t0 > max_wait:
            raise SystemExit(f"box agent still busy after {max_wait}s (job: {cur})")
        print(f"[runner] box busy with {cur}; waiting...", flush=True)
        time.sleep(30)


def submit(script_path, name):
    script = open(script_path).read()
    return api("/submit", {"name": name, "script": script})["job_id"]


def poll(job_id, max_wait=4200):
    t0 = time.time()
    while True:
        st = api(f"/status?id={job_id}")
        if st.get("state") in ("done", "finished", "complete", "failed", "error"):
            return st
        if time.time() - t0 > max_wait:
            raise SystemExit(f"job {job_id} did not finish within {max_wait}s")
        time.sleep(20)


def fetch_verdict_file():
    fetch = ("print(open('/home/user/runner-work/verdict.txt').read(), flush=True)\n")
    jid = submit_text(fetch, "runner-fetch-verdict")
    st = poll(jid, max_wait=300)
    return st.get("output_tail", "")


def submit_text(script, name):
    return api("/submit", {"name": name, "script": script})["job_id"]


def main():
    wait_idle()
    job_id = submit(JOB, "gfx1010-verification-runner")
    print(f"[runner] submitted {job_id}", flush=True)
    st = poll(job_id)
    tail = st.get("output_tail", "")
    m = re.search(r"===RUNNER_VERDICT_BEGIN===\n(.*?)===RUNNER_VERDICT_END===", tail, re.S)
    if not m:
        print("[runner] verdict block not in job tail; fetching from box file...", flush=True)
        tail2 = fetch_verdict_file()
        m = re.search(r"===RUNNER_VERDICT_BEGIN===\n(.*?)===RUNNER_VERDICT_END===", tail2, re.S)
        if not m:
            m = re.search(r"(staged_ok=.*?OVERALL=\w+)", tail2, re.S)
            if not m:
                print(tail[-3000:])
                raise SystemExit("could not retrieve verdict block")
    kv = {}
    s3_cases = []
    for line in m.group(1).strip().splitlines():
        if line.startswith("s3_case "):
            s3_cases.append(line[len("s3_case "):])
        elif line.startswith("s1_device="):
            kv["s1_device"] = line[len("s1_device="):]
        else:
            for k, v in re.findall(r"(\w+)=(\S+)", line):
                kv[k] = v

    def pf(b):
        return "PASS" if b == "True" else "FAIL"

    print()
    print("=" * 72)
    print("GFX1010 HIPBLASLt VERIFICATION - VERDICT PAGE")
    print(f"Box job: {job_id}   Install under test: ~/hipblaslt-gfx1010-install")
    print("=" * 72)
    print(f"Staging (production install + fixed writer's proof library): "
          f"{'OK' if kv.get('staged_ok') == 'True' else 'FAILED'}")
    print("-" * 72)
    print("[1] FP16 PROOF SUITE (Stage 9 suite, Stage 12 corrected probe)")
    print(f"    device: {kv.get('s1_device', '?')}")
    print(f"    cases run: {kv.get('s1_cases', '?')} (expected 11), "
          f"algos per case: {kv.get('s1_algos_per_case', '?')}, "
          f"case/algo lines: {kv.get('s1_case_algo_lines', '?')}")
    print(f"    total mismatches: {kv.get('s1_total_mismatches', '?')}, "
          f"PROBE_FAILS={kv.get('s1_probe_fails', '?')}, PROBE_EXIT={kv.get('s1_probe_exit', '?')}")
    print(f"    => {pf(kv.get('s1_pass'))}")
    print("-" * 72)
    print("[2] WRITE CENSUS (Stages 10-11 census3 harness, 64^3, D in 32 MiB sea)")
    print(f"    algos returned: {kv.get('s2_algos', '?')}")
    print(f"    nonzero writes: {kv.get('s2_nz', '?')} (expected 2048), "
          f"window: [{kv.get('s2_first', '?')}, {kv.get('s2_last', '?')}] (expected [0, 4063])")
    print(f"    address/value law violations: {kv.get('s2_law_violations', '?')}, "
          f"C-buffer writes: {kv.get('s2_c_nz', '?')}")
    print(f"    => {pf(kv.get('s2_pass'))}")
    print("-" * 72)
    print("[3] FP32 CONTROL (Stage 3 probe vs CPU FP64, production install)")
    for c in s3_cases:
        print(f"    NT {c}")
    print(f"    NN 256x64x32 NO_ALGO (as designed): {kv.get('s3_nn_no_algo', '?')}")
    print("    note: FP64 DD cases fault - pre-existing Stage 3 BLOCKED, not counted")
    print(f"    => {pf(kv.get('s3_pass'))}")
    print("=" * 72)
    print(f"OVERALL: {kv.get('OVERALL', 'UNKNOWN')}")
    print("=" * 72)
    return 0 if kv.get("OVERALL") == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
