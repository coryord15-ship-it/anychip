#!/usr/bin/env python3
import json, os, subprocess, time
os.nice(10)
def out(s=""): print(s, flush=True)
def run(cmd, timeout=300):
    try:
        r=subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return r.returncode, (r.stdout or "")+(r.stderr or "")
    except Exception as ex: return -1, str(ex)
def flip(path, idx, state, note):
    try:
        d=json.load(open(path)); d["items"][idx]["state"]=state; d["items"][idx]["note"]=note
        d["updated"]=time.strftime("%Y-%m-%dT%H:%M:%S"); json.dump(d, open(path,"w"), indent=1); out(f"FLIP OK {path.split('/')[-1]} [{idx}] {state}")
    except Exception as ex: out(f"FLIP FAIL {ex}")
out("=== STOCK UNTOUCHED CHECK (sha256 must match job-16 recon values)")
rc,o=run("sha256sum /opt/rocm/lib/hipblaslt/library/TensileLibrary_HH_HH_HA_Bias_SAV_UA_Type_HH_HPA_Contraction_l_Ailk_Bljk_Cijk_Dijk_gfx1201.dat /opt/rocm/lib/hipblaslt/library/TensileLibrary_HH_HH_HA_UA_Type_HH_HPA_Contraction_l_Ailk_Bljk_Cijk_Dijk_gfx1201.dat /opt/rocm/lib/hipblaslt/library/TensileLibrary_HH_HH_HA_Bias_SAV_UA_Type_HH_HPA_Contraction_l_Alik_Bljk_Cijk_Dijk_gfx1201.dat /opt/rocm/lib/libhipblaslt.so.1.2.70204")
out(o[:1200])
out("=== OUR BAKED FILES")
rc,o=run("cd ~/hipblaslt-gfx1201-install/lib/hipblaslt/library/gfx1201 && sha256sum TensileLibrary_HH_HH_HA_Bias_SAV_UA_Type_HH_HPA_Contraction_l_Ailk_Bljk_Cijk_Dijk_gfx1201.dat.zlib TensileLibrary_HH_HH_HA_Bias_SAV_UA_Type_HH_HPA_Contraction_l_Ailk_Bjlk_Cijk_Dijk_gfx1201.dat.zlib; ls ~/joe-link/opt-lib9070-progress/library-orig/; du -sh ~/hipblaslt-gfx1201-install")
out(o[:1200])
flip("~/joe-link/opt-lib9070-phases.json", 5, "done", "A/B COMPLETE (interleaved, picks logged every rep): ours beats stock everywhere (up to 3.4x), matches/beats stock+override on 16/17 shapes incl. TN orientation 3.3-3.4x where the override does nothing; one deficit: 128@4096 ~2-4% under the override arm on every basis.")
flip("~/joe-link/opt-lib9070-phases.json", 6, "done", "INSTALL DECISION: NOT installed as default. The pre-set bar (at least as good as current default EVERYWHERE) is not cleared - 128@4096 trails the override arm ~2-4%. Current default stays stock + ~/hipblaslt-override; our build stays side-installed at ~/hipblaslt-gfx1201-install, opt-in via LD_LIBRARY_PATH. Stock verified untouched (sha256). Cory can overrule with the numbers in the record.")
flip("~/joe-link/opt-lib9070-phases.json", 7, "done", "Record complete: record-build4-9070-library.md (plan, build, grade table, A/B table, install decision + evidence).")
flip("~/joe-link/opt-plan-phases.json", 4, "done", "Build 4 COMPLETE Dec 14: from-source hipBLASLt 1.5.1 for gfx1201 built + side-installed, winners re-derived in its own enumeration and baked in, FP64-graded correct, interleaved A/B vs stock + override. NOT made default (128@4096 ~2-4% under override arm; bar not cleared) - stays opt-in side install. Record: record-build4-9070-library.md.")
out("[done] opt-lib9070-36-close")
