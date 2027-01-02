#!/usr/bin/env python3
import os, subprocess, time
os.environ.setdefault("OMP_NUM_THREADS","8")
try: os.nice(10)
except: pass
def out(s=""): print(s, flush=True)
def hb(m=""): out(f"[hb] {time.strftime('%H:%M:%S')} {m}")
def run(cmd, timeout=900, env=None):
    e=dict(os.environ); e.update(env or {})
    try:
        r=subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, env=e, executable="/bin/bash")
        return r.returncode, (r.stdout or "")+(r.stderr or "")
    except Exception as ex: return -9, f"ERR {ex}"
W="~/sweep/rem2"
run("for a in 0000:07:00.0 0000:07:00.1; do echo on | sudo -n tee /sys/bus/pci/devices/$a/power/control >/dev/null 2>&1; echo \"$a control=$(cat /sys/bus/pci/devices/$a/power/control)\"; done")
rc,o=run("sed -n '1,80p' ~/src/rocm-libraries/projects/hipsparselt/clients/samples/example_spmm_strided_batched.cpp | grep -n 'argv\\|atoi\\|usage\\|Usage' ; grep -n 'argv\\|atoi' ~/src/rocm-libraries/projects/hipsparselt/clients/samples/example_spmm_strided_batched.cpp | head -12; sed -n '25,60p' ~/src/rocm-libraries/projects/rocalution/clients/samples/simple-spmv.cpp")
out("ARGS "+o[:3000])
# generate a small SPD-ish matrix market file (tridiagonal 64x64)
rc,o=run(f"""python3 - <<'EOF'
n=64; entries=[]
for i in range(n):
    entries.append((i+1,i+1,4.0))
    if i>0: entries.append((i+1,i, -1.0))
    if i<n-1: entries.append((i+1,i+2, -1.0))
with open('{W}/tri64.mtx','w') as f:
    f.write('%%MatrixMarket matrix coordinate real general\\n')
    f.write(f'{{n}} {{n}} {{len(entries)}}\\n'.replace('{{n}}',str(n)).replace('{{len(entries)}}',str(len(entries))))
    for r,c,v in entries: f.write(f'{{r}} {{c}} {{v}}\\n'.replace('{{r}}',str(r)).replace('{{c}}',str(c)).replace('{{v}}',str(v)))
print('mtx written')
EOF
head -4 {W}/tri64.mtx""")
out("MTX "+o[:400])
CHIPS=[("1","gfx1010",{}),("0","gfx1201",{"TENSILE_AUTO_GSU_ALGO":"1"}),("2","gfx1036",{"HSA_OVERRIDE_GFX_VERSION":"10.3.6"})]
for vis,arch,extra in CHIPS:
    env={"HIP_VISIBLE_DEVICES":vis}; env.update(extra)
    rc,o=run(f"{W}/probe", timeout=60, env=env); out(f"PROBE {arch}: {o.strip()[-140:]}")
    hb(f"run spmv {arch}")
    rc,o=run(f"timeout 240 {W}/spmv {W}/tri64.mtx 2>&1 | tail -12; echo RUN_RC=${{PIPESTATUS[0]}}", timeout=300, env=env)
    out(f"RUN spmv {arch}: {o.strip()[-1400:]}")
out("[done] remainder5")
