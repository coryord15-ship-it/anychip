#!/usr/bin/env python3
import json, time
def flip(fname, idx, state, note):
    p=f"~/joe-link/{fname}"
    d=json.load(open(p)); d["items"][idx]["state"]=state; d["items"][idx]["note"]=note; d["updated"]=time.strftime("%Y-%m-%dT%H:%M:%S"); json.dump(d, open(p,"w"), indent=1)
flip("opt-hollow-phases.json",7,"done","MIOpen built+installed to ~/miopen-gfx1010-install (1.7G, HIPCONV=OFF - hipconv needs a clang builtin ROCm 7.2.4 lacks, verbatim in record; CLANG_TIDY_EXE=/bin/true shim for missing clang-tidy)")
flip("opt-hollow-phases.json",8,"done","MIOpen grade PASS: FIND st=0 found=1 algo=1, FWD st=0, conv rel err 1.861e-07 vs naive FP64 CPU conv (stock-on-9070 was 1.36e-07)")
flip("opt-hollow-phases.json",9,"done","Catalog: rocRAND built+broken; rocSPARSE built+correct; hipSOLVER built+correct; MIOpen built+correct - full record-build2")
flip("opt-hollow-phases.json",10,"done","Record: record-build2-hollow-libraries.md stands alone in the goal hidden_files")
flip("opt-plan-phases.json",2,"done","Build 2 COMPLETE Dec 14: rocSPARSE built+correct (SpMV 7.008e-08), hipSOLVER built+correct (Cholesky 2.014e-07), MIOpen built+correct (conv 1.861e-07) - all from source into side prefixes, stock untouched. rocRAND built+broken: builds with verified gfx1010 code but every generate segfaults in its host launch dispatch (gdb in record). Root find: single-arch gfx1010 fatbins segfault at launch in libamdhip64; multi-arch fatbin cures the stub path.")
print("CLOSE FLIPS OK")
print("[done] opt-hollow-close")
