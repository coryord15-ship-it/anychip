#!/usr/bin/env python3
import json, os, subprocess, time
os.nice(10); os.environ.setdefault("OMP_NUM_THREADS","8")
def out(s=""): print(s, flush=True)
def hb(m=""): out(f"[hb] {time.strftime('%H:%M:%S')} {m}")
def run(cmd, timeout=600):
    try:
        r=subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return r.returncode, (r.stdout or "")+(r.stderr or "")
    except Exception as e: return -1, str(e)
def flip(path, idx, state, note):
    try:
        d=json.load(open(path)); d["items"][idx]["state"]=state; d["items"][idx]["note"]=note
        d["updated"]=time.strftime("%Y-%m-%dT%H:%M:%S"); json.dump(d, open(path,"w"), indent=1); out(f"FLIP OK [{idx}] {state}")
    except Exception as e: out(f"FLIP FAIL {e}")
out("=== PHASE STATES NOW")
for p in ["~/joe-link/opt-lib9070-phases.json"]:
    d=json.load(open(p)); out(p+" :: "+"; ".join(f"{i}:{it.get('state')}" for i,it in enumerate(d["items"])))
hb("worktree create")
rc,o=run("cd ~/src/rocm-libraries && git worktree add --detach ~/src/rocm-libraries-1201lt a834f960 2>&1 | tail -3; cd ~/src/rocm-libraries-1201lt && git log --oneline -1", timeout=900)
out(o[-1200:])
out("=== 1010 BUILD CACHE FLAGS")
rc,o=run("grep -E '^(CMAKE_BUILD_TYPE|CMAKE_INSTALL_PREFIX|GPU_TARGETS|AMDGPU_TARGETS|Tensile|BUILD_|CMAKE_CXX_COMPILER:|CMAKE_C_COMPILER:|LAZY|LEGACY|ENABLE_)' ~/hipblaslt-1010-build/CMakeCache.txt 2>/dev/null | head -40; ls ~/hipblaslt-1010-build/ | head"); out(o[:3000])
out("=== 1010 INSTALL LAYOUT")
rc,o=run("ls ~/hipblaslt-gfx1010-install/; ls ~/hipblaslt-gfx1010-install/lib/ | head; du -sh ~/hipblaslt-gfx1010-install"); out(o[:1500])
out("=== BENCH.CPP")
rc,o=run("cat ~/joe-link/gap-probe/bench.cpp"); out(o[:3400])
out("[done] opt-lib9070-05-source")
