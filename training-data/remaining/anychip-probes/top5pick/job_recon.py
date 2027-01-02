import os, subprocess, threading, time
_stop=False
def hb():
    t0=time.time()
    while not _stop:
        time.sleep(30); print(f"[hb {int(time.time()-t0)}s]", flush=True)
threading.Thread(target=hb, daemon=True).start()
def sh(c):
    print("+", c, flush=True)
    r=subprocess.run(c, shell=True, capture_output=True, text=True)
    print(r.stdout[-4000:], r.stderr[-1000:], f"[rc {r.returncode}]", flush=True)
sh("ls ~ | head -60")
sh("ls -la ~/hipblaslt-override/ 2>&1 | head -40")
sh("ls -la ~/wave4-results-g1/ 2>&1; wc -l ~/wave4-results-g1/results.jsonl 2>&1; ls -la ~/top5pick 2>&1 | head")
sh("/opt/rocm/bin/rocminfo 2>/dev/null | grep -E 'Name:|Marketing' | head -20")
sh("cat /opt/rocm/.info/version 2>/dev/null; /opt/rocm/bin/hipcc --version 2>&1 | head -3")
sh("python3 -c \"import json; rows=[json.loads(l) for l in open('~/wave4-results-g1/results.jsonl')]; p46=[r for r in rows if r.get('phase')=='p46']; print('total rows', len(rows)); print('p46 rows', len(p46)); print('p46 with candidates', sum(1 for r in p46 if 'candidates' in r)); import collections; print(collections.Counter((r.get('mode')) for r in p46))\"")
_stop=True
print("RECON_DONE", flush=True)
