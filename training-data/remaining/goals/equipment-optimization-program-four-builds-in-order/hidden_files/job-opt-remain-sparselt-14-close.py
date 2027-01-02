import subprocess, json, time
def run(c,t=300):
    r=subprocess.run(c,shell=True,capture_output=True,text=True,timeout=t,executable="/bin/bash"); return (r.stdout+r.stderr)
def out(s=""): print(s,flush=True)
out("WATCH: "+run("curl -s http://127.0.0.1:8799/watch | grep -o 'SPARSELT DIAG\\|ROCSHMEM\\|tabOptSparselt\\|tabOptRocshmem' | sort | uniq -c"))
out("OPT_ENDPOINT: "+run("curl -s 'http://127.0.0.1:8799/opt/sparselt' | head -c 400; echo"))
out("STOCK: "+run("ls -la /opt/rocm/lib/libhipsparselt.so.0.2.70204; find /opt/rocm/lib/hipsparselt -newer /opt/rocm/lib/libhipsparselt.so.0.2.70204 2>/dev/null | head -3; echo stock-check-done"))
PH=json.load(open("~/joe-link/opt-sparselt-phases.json"))
PH["headline"]="hipSPARSELT DIAGNOSIS - DONE. VERDICT (both chips): GENUINELY NO SOLUTIONS on consumer RDNA. gfx1201 (RX 9070 XT) and gfx1010 (RX 5700 XT) alike: every fully-conforming case (FP16/BF16/INT8, STRIP and TILE structured sparsity, sparse A or B, 64/128/256/1024, batch 1 and 2) passes descriptor init and matmul-descriptor init, then hipsparseLtMatmulAlgSelectionInit returns 10 = HIPSPARSE_STATUS_NOT_SUPPORTED with the library's own stderr: cannot load TensileLibrary_lazy_<arch>.dat / Could not initialize Tensile library / There are no solutions for this problem size. The installed kernel database ships ONLY gfx942 (83 files) and gfx950 (115 files) - zero gfx1201/gfx1010 files; upstream's supported-architectures list is gfx942/gfx950/gfx1250 only. The sweep's test was ALSO non-conforming in one way - the shipped example's default dims are m=127, k=129, not multiples of 8, so its default run fails even earlier at descriptor init - but fixing that changes nothing. Record: record-sparselt-diag.md."
PH["items"][3]["state"]="done"; PH["items"][3]["note"]="Record written: record-sparselt-diag.md - per-chip verdict GENUINELY NO SOLUTIONS, with the deciding evidence (alg-selection status 10 on all 11 conforming cases per chip, missing TensileLibrary_lazy_<arch>.dat, gfx942/gfx950-only kernel DB, upstream supported-arch list)."
PH["updated"]="2026-12-14T15:32:00"
open("~/joe-link/opt-sparselt-phases.json","w").write(json.dumps(PH)+"\n")
out("PHASES_FINAL_FLIPPED")
out("[done] close")
time.sleep(15)
