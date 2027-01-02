import subprocess, threading, time, os, sys, json

_stop = False
def heartbeat():
    t0 = time.time()
    while not _stop:
        time.sleep(30); print(f"[hb {int(time.time()-t0)}s]", flush=True)
threading.Thread(target=heartbeat, daemon=True).start()

HOME = os.path.expanduser("~")
OUT = os.path.join(HOME, "wave4-results-g4"); os.makedirs(OUT, exist_ok=True)
jf = open(OUT + '/results.jsonl', 'w')
def emit(row):
    jf.write(json.dumps(row) + '\n'); jf.flush()
    print('[%s] %s' % (time.strftime('%H:%M:%S'), str(row)[:800]), flush=True)

def sh(cmd, t=180):
    try:
        pr = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=t)
        return (pr.stdout + pr.stderr).strip()
    except Exception as e:
        return f"ERR {e}"

# ---- #16 Lock Audit: machine state ----
emit({'phase': 'p16_fixstate', 'power_control': sh("for d in /sys/bus/pci/devices/*/; do echo \"$d $(cat $d/power/control 2>/dev/null) $(cat $d/vendor 2>/dev/null) $(cat $d/class 2>/dev/null)\"; done | grep -i '0x1002' ")})
emit({'phase': 'p16_rocm_smi', 'out': sh("/opt/rocm/bin/rocm-smi --showproductname --showmeminfo vram 2>/dev/null | head -30")})
emit({'phase': 'p16_versions', 'rocm': sh("cat /opt/rocm/.info/version 2>/dev/null; /opt/rocm/bin/rocminfo 2>/dev/null | grep -i 'runtime version\\|driver version' | head -4")})
# emulated-path assets for gfx1010 (per Cory's Dec 31 rule: these are the only sanctioned 5700 routes)
emit({'phase': 'p16_emu_assets', 'out': sh("find /opt ~ -maxdepth 6 \\( -iname '*gfx1010*' -o -iname '*hipblaslt*seed*' -o -iname '*emu*' \\) 2>/dev/null | grep -v -e wave4-results -e joe-link/jobs | head -40")})
emit({'phase': 'p16_rocblas_libs', 'out': sh("ls /opt/rocm/lib/rocblas/library/ 2>/dev/null | head -20; ls /opt/rocm/lib/hipblaslt/library/ 2>/dev/null | head -10")})
emit({'phase': 'p16_patched_tables', 'out': sh("ls ~/hipblaslt-gfx1201-patched 2>/dev/null | head -5; du -sh ~/hipblaslt-gfx1201-patched 2>/dev/null")})
# wave-4 measured ceilings already on this box (9070, stock path — the 9070 has no emulated-path rule)
best = {}
for d in ('wave4-results-g1', 'wave4-results-g2b', 'wave4-results-g3c'):
    p = os.path.expanduser('~/%s/results.jsonl' % d)
    if os.path.exists(p):
        best[d] = sum(1 for _ in open(p))
emit({'phase': 'p16_wave4_raw_files', 'line_counts': best})

# ---- #49 llama.cpp leg ----
SRC = os.path.expanduser('~/wave4-llama/src')
emit({'phase': 'p49_ggml_workspace', 'out': sh(f"grep -rn 'workspace' {SRC}/ggml/src/ggml-hip/ggml-hip.cpp 2>/dev/null | grep -i -e 'size' -e 'alloc' -e 'pool' | head -15; grep -rn 'GGML_CUDA.*WORKSPACE\\|cuBLAS.*workspace\\|hipblas.*workspace\\|setWorkspace' {SRC}/ggml/src/ggml-hip/*.cpp {SRC}/ggml/src/ggml-hip/*.h 2>/dev/null | head -10")})
emit({'phase': 'p49_ggml_files', 'out': sh(f"ls {SRC}/ggml/src/ggml-hip/ | head; grep -rn 'hipblasLtMatmul' {SRC}/ggml/src/ggml-hip/ggml-hip.cpp | head -5")})
jf.close()
print('G4 DONE', flush=True)
_stop = True
