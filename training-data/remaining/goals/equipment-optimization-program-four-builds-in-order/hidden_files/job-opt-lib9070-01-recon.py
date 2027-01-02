#!/usr/bin/env python3
import json, os, subprocess, time
os.nice(10); os.environ.setdefault("OMP_NUM_THREADS","8")
def out(s=""): print(s, flush=True)
def hb(m=""): out(f"[hb] {time.strftime('%H:%M:%S')} {m}")
def run(cmd, timeout=300):
    try:
        r=subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return r.returncode, (r.stdout or "")+(r.stderr or "")
    except Exception as e: return -1, str(e)
def flip(path, idx, state, note):
    try:
        d=json.load(open(path)); d["items"][idx]["state"]=state; d["items"][idx]["note"]=note
        d["updated"]=time.strftime("%Y-%m-%dT%H:%M:%S"); json.dump(d, open(path,"w"), indent=1); out(f"FLIP OK {path} [{idx}] -> {state}")
    except Exception as e: out(f"FLIP FAIL {path} {e}")

for ph in ["~/joe-link/opt-lib9070-phases.json","~/joe-link/opt-plan-phases.json"]:
    out(f"=== PHASEFILE {ph}")
    try: out(open(ph).read())
    except Exception as e: out(f"MISSING {e}")
flip("~/joe-link/opt-plan-phases.json", 4, "running", "Build 4 9070 XT own-library build running Dec 14: plan written, recon in progress.")
flip("~/joe-link/opt-lib9070-phases.json", 0, "done", "Plan written into record-build4-9070-library.md before any build (Dec 14).")
flip("~/joe-link/opt-lib9070-phases.json", 1, "running", "Source pin + recon running.")

hb("recon start")
out("=== GPU")
rc,o=run("rocm-smi --showproductname; rocm-smi --showmeminfo vram | head -20; rocm-smi --showclocks | head -30"); out(o[:3000])
out("=== TN EXTENSION")
rc,o=run("ls -la ~/hipblaslt-override/ ~/hipblaslt-override/library/ 2>/dev/null; echo ---; cat ~/hipblaslt-override/TN-EXTENSION.md 2>/dev/null"); out(o[:8000])
out("=== BYPASS PACKAGE")
rc,o=run("ls -la ~/hipblaslt-bypass-gfx1201/ 2>/dev/null; find ~/hipblaslt-bypass-gfx1201 -maxdepth 2 -type f | head -40"); out(o[:3000])
out("=== SRC TREES")
rc,o=run("cd ~/src/rocm-libraries && git log --oneline -1 && git status --porcelain | head -5; git worktree list; ls ~/src/ | head -30; df -h /home /mnt/nvme-stage 2>/dev/null"); out(o[:3000])
out("=== HIPBLASLT PROJECT")
rc,o=run("ls ~/src/rocm-libraries/projects/hipblaslt/; ls ~/src/rocm-libraries/projects/hipblaslt/library/src/amd_detail/rocblaslt/src/Tensile/Logic/asm_full/ 2>/dev/null | head; ls ~/src/rocm-libraries/projects/hipblaslt/library/src/amd_detail/rocblaslt/src/Tensile/Logic/asm_full/gfx1201/ 2>/dev/null | head -20; ls -d ~/hipblaslt*build* ~/hipblaslt-gfx1010-install 2>/dev/null"); out(o[:4000])
out("=== STOCK HIPBLASLT")
rc,o=run("ls -la /opt/rocm/lib/libhipblaslt* 2>/dev/null; ls /opt/rocm/lib/hipblaslt/library/ | grep -i gfx1201 | head -30; ls /opt/rocm/lib/hipblaslt/library/ | wc -l; du -sh /opt/rocm/lib/hipblaslt/library/"); out(o[:4000])
out("=== BENCH HARNESS HUNT")
rc,o=run("find ~ -maxdepth 3 -iname '*bench*' \\( -name '*.cpp' -o -name '*.py' -o -name '*.sh' \\) 2>/dev/null | grep -i -e blas -e gemm -e tensile | head -30; echo ---; ls ~/joe-link/ | head -60; echo ---; find ~ -maxdepth 2 -iname '*ab*' -o -maxdepth 2 -iname '*grade*' 2>/dev/null | grep -v joe-link | head -20"); out(o[:4000])
out("=== CMAKE / TOOLS")
rc,o=run("cmake --version | head -1; ninja --version 2>/dev/null; nproc; free -g | head -2; python3 --version; ls /opt/rocm/bin/hipcc"); out(o[:1500])
out("[done] opt-lib9070-01-recon")
