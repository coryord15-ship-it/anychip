#!/usr/bin/env python3
"""Lane 3 step 1 RECON: rocBLAS Tensile inventory for gfx1201, version,
pick-steering / override mechanisms, recorded verbatim."""
import glob, json, os, subprocess, time
os.nice(10)
os.environ.setdefault("TENSILE_AUTO_GSU_ALGO", "1")
HOME = "~"
WORK = f"{HOME}/hunt-picks"
os.makedirs(WORK, exist_ok=True)
PH = f"{HOME}/joe-link/hunt-picks-phases.json"

def out(s=""): print(s, flush=True)
def hb(m=""): out(f"[hb] {time.strftime('%H:%M:%S')} {m}")
def flip(idx, state, note=None):
    try:
        d = json.load(open(PH))
        d["items"][idx]["state"] = state
        if note is not None: d["items"][idx]["note"] = note
        d["updated"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        json.dump(d, open(PH, "w"), indent=1)
    except Exception as e:
        out(f"flip fail: {e!r}")
def run(cmd, timeout=120, env=None):
    e = dict(os.environ); e.update(env or {})
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, env=e)
        return p.returncode, (p.stdout or "") + (p.stderr or "")
    except Exception as ex:
        return -1, repr(ex)

flip(0, "running", "Recon job running: inventorying rocBLAS library, gfx1201 Tensile files, steering mechanisms.")
hb("recon start")
R = {}

rc, o = run("cat /opt/rocm/.info/version 2>/dev/null; ls /opt/rocm/ | head -30; readlink -f /opt/rocm")
out("== ROCm root ==\n" + o); R["rocm_root"] = o.strip()
rc, o = run("ls -la /opt/rocm/lib/rocblas/ 2>/dev/null; echo ---; ls -la /opt/rocm/lib/rocblas/library/ 2>/dev/null | head -80")
out("== rocblas lib dir ==\n" + o[:6000])
rc, o = run("du -sh /opt/rocm/lib/rocblas/library/ 2>/dev/null; find /opt/rocm/lib/rocblas/library/ -type f | wc -l; find /opt/rocm/lib/rocblas/library/ -type f -name '*gfx1201*' | head -60")
out("== gfx1201 files ==\n" + o)
R["gfx1201_files"] = o.strip()
rc, o = run("find /opt/rocm/lib/rocblas/library/ -type f | sed 's/.*\\.//' | sort | uniq -c | sort -rn; echo ---SIZES---; ls -laS /opt/rocm/lib/rocblas/library/ | head -25")
out("== library file types/sizes ==\n" + o)
rc, o = run("ls /opt/rocm/bin/ | grep -i -E 'rocblas|bench'; ls /opt/rocm/lib/librocblas* 2>/dev/null; ls ~/src/ 2>/dev/null")
out("== bench + libs + src ==\n" + o)
rc, o = run("grep -rn 'ROCBLAS_TENSILE_LIBPATH\\|ROCBLAS_LAYER\\|ROCBLAS_LOG' /opt/rocm/include/rocblas/ 2>/dev/null | head -40")
out("== header env mentions ==\n" + o)
rc, o = run("strings /opt/rocm/lib/librocblas.so 2>/dev/null | grep -i -E '^ROCBLAS_|TENSILE_LIBPATH|ROCBLAS_LAYER' | sort -u | head -60")
out("== librocblas env strings ==\n" + o)
R["env_strings"] = o.strip()
rc, o = run("grep -rn 'rocblas_set_solution_index\\|solution_index' /opt/rocm/include/rocblas/*.h 2>/dev/null | head -30")
out("== solution-index API in headers ==\n" + o)
rc, o = run("ls ~/hipblaslt-override/ 2>/dev/null; echo ---; head -60 ~/hipblaslt-override/TN-EXTENSION.md 2>/dev/null; echo ---PKG---; ls ~/hipblaslt-bypass-gfx1201/ 2>/dev/null | head")
out("== hipblaslt override model ==\n" + o[:4000])
rc, o = run("ls -d ~/torch1201-venv ~/gpu-venv ~/*venv* 2>/dev/null; ls ~/survey/ 2>/dev/null | head -20; which python3; python3 -c 'import torch; print(torch.__version__)' 2>&1 | head -3")
out("== venvs/survey ==\n" + o)
rc, o = run("rocm-smi --showproductname 2>/dev/null | head -20; rocminfo 2>/dev/null | grep -E 'Name:|Marketing' | head -20")
out("== devices ==\n" + o)
rc, o = run("ls /opt/rocm/bin/rocblas-bench 2>/dev/null; find / -name 'rocblas-bench' -not -path '*/proc/*' 2>/dev/null | head; find ~/src -maxdepth 3 -name '*rocblas*' 2>/dev/null | head")
out("== rocblas-bench hunt ==\n" + o)
# one gfx1201 logic file: head to learn format
rc, o = run("f=$(find /opt/rocm/lib/rocblas/library/ -name '*gfx1201*' -name '*.yaml' | head -1); echo FILE=$f; head -c 2000 \"$f\" 2>/dev/null; echo; f2=$(find /opt/rocm/lib/rocblas/library/ -name '*gfx1201*' | head -3); echo ANY=$f2")
out("== sample gfx1201 logic ==\n" + o[:3000])
json.dump(R, open(f"{WORK}/recon.json", "w"), indent=1)
flip(0, "done", "Recon done - see job log hunt-picks-01 + ~/hunt-picks/recon.json on box.")
hb("recon done")
out("RECON DONE")
