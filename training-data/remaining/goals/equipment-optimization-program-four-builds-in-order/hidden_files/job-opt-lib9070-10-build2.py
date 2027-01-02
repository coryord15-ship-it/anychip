#!/usr/bin/env python3
import os, subprocess, time
os.nice(10); os.environ.setdefault("OMP_NUM_THREADS","8")
def out(s=""): print(s, flush=True)
def hb(m=""): out(f"[hb] {time.strftime('%H:%M:%S')} {m}")
def run(cmd, timeout=6400):
    try:
        r=subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return r.returncode, (r.stdout or "")+(r.stderr or "")
    except subprocess.TimeoutExpired:
        return -9, "TIMEOUT"
    except Exception as e: return -1, str(e)
out("=== YAML CHECKS")
rc,o=run("~/.local/bin/python3.11 -c 'import yaml; print(\"py311 yaml OK\", yaml.__version__)' 2>&1; /usr/bin/python3 -c 'import yaml; print(\"sys py yaml OK\")' 2>&1; ls ~/hipblaslt-1010-build/Tensile/library/ 2>/dev/null | head -5; grep -m2 -i 'python' ~/hipblaslt-1010-build/CMakeCache.txt | head -5", timeout=120); out(o[:1500])
hb("reconfigure testing off")
rc,o=run("cmake -S ~/src/rocm-libraries-1201lt/projects/hipblaslt -B ~/hipblaslt-1201-build -DHIPBLASLT_BUILD_TESTING=OFF -DBUILD_TESTING=OFF >> ~/hipblaslt-gfx1201-configure.log 2>&1; echo RECFG_RC=$?", timeout=900)
out(o.strip()[-200:])
hb("build resume")
LOG="~/hipblaslt-gfx1201-build.log"
t0=time.time()
rc,o=run(f"nice -n 10 cmake --build ~/hipblaslt-1201-build -j8 >> {LOG} 2>&1; echo BUILD_RC=$?")
out("BUILD "+o.strip()[-200:])
try:
    txt=open(LOG).read(); lines=txt.strip().split("\n"); pct=[l for l in lines if "%]" in l]
    out("LOG_LAST_PCT "+(pct[-1] if pct else "none")); out("LOG_TAIL "+"\n".join(lines[-8:])[-1800:])
    out(f"ELAPSED_MIN={round((time.time()-t0)/60,1)}")
except Exception as e: out(f"LOGREAD {e}")
out("[done] opt-lib9070-10-build2")
