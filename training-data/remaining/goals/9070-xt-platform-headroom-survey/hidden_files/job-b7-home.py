#!/usr/bin/env python3
"""Survey B7a: find the home .dat for torch's TN call — the file whose Matching
table maps key [1024,2048,1,2048] to solution 86617. Also patch proof_tn with
PT_SKIP_GRADE / PT_ITERS for the sweep."""
import glob, os, subprocess
os.nice(10)
HOME = "~"
D = f"{HOME}/survey/b"
def out(s=""): print(s, flush=True)
def run(cmd, timeout=600, env=None):
    e = dict(os.environ)
    if env: e.update(env)
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, env=e)
        return r.returncode, (r.stdout or "") + (r.stderr or "")
    except subprocess.TimeoutExpired:
        return -9, "TIMEOUT"
PROBE = r'''
import msgpack, glob
for path in sorted(glob.glob("/opt/rocm/lib/hipblaslt/library/TensileLibrary_HH_HH_HA_*_gfx1201.dat")):
    try:
        with open(path, "rb") as f: data = msgpack.unpack(f, raw=False, strict_map_key=False)
    except Exception as e:
        print(path.split("/")[-1], "UNPACK_ERR", e); continue
    sols = data.get("solutions") or []
    ids = {s.get("index") for s in sols if isinstance(s, dict)}
    rows = (data.get("library") or {}).get("rows") or []
    tbl = []
    if rows: tbl = (rows[0].get("library") or {}).get("table") or []
    hit = [e for e in tbl if e.get("key") == [1024, 2048, 1, 2048]]
    print(path.split("/")[-1], "| solutions:", len(sols), "| has86617:", 86617 in ids,
          "| table entries:", len(tbl), "| key1024x2048:", hit)
'''
open("/tmp/b7_probe.py", "w").write(PROBE)
rc, o = run(f"{HOME}/torch1201-venv/bin/python /tmp/b7_probe.py 2>&1 | head -30", timeout=600)
out(o[-2600:])
src = open(f"{D}/proof_tn.cpp").read()
if "PT_SKIP_GRADE" not in src:
    src = src.replace('printf("GRADE rel=%.3e\\n", sqrt(num/den));',
                      'if (!getenv("PT_SKIP_GRADE")) printf("GRADE rel=%.3e\\n", sqrt(num/den));')
    src = src.replace("for (int i=0;i<50;i++) call();",
                      'int iters = getenv("PT_ITERS") ? atoi(getenv("PT_ITERS")) : 50;\n        for (int i=0;i<iters;i++) call();')
    src = src.replace('double tf = 2.0*M*N*K / (ms/50.0) / 1e9;', 'double tf = 2.0*M*N*K / (ms/iters) / 1e9;')
    src = src.replace('printf("PASS%d %.4f ms %.1f TF\\n", pass, ms/50.0, tf);', 'printf("PASS%d %.4f ms %.1f TF\\n", pass, ms/iters, tf);')
    open(f"{D}/proof_tn.cpp", "w").write(src)
    rc, o = run(f"cd {D} && /opt/rocm/bin/hipcc -O3 --offload-arch=gfx1201 proof_tn.cpp -o proof_tn -lhipblaslt 2>&1 | grep -E 'error' | head -5; ls -la proof_tn")
    out("== patched rebuild rc=" + str(rc)); out(o[-400:])
out("B7A DONE")
