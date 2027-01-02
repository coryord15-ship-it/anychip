import json, os, subprocess, time

OUT = os.path.expanduser("~/battery-out")
WORK = os.path.expanduser("~/battery-out/exposure")
res = {}

def beat(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)

def sh(cmd, timeout=300, cwd=WORK):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True,
                       timeout=timeout, cwd=cwd)
    return r.returncode, (r.stdout + r.stderr)

beat("save-temps device assembly grep")
rc, out = sh("rm -f fp8sig-*.s dev_*.s; /opt/rocm/bin/hipcc -O2 --offload-arch=gfx1201 "
             "--save-temps=cwd -c fp8sig.cpp -o fp8sig.o 2>&1 | head -3; "
             "ls *.s 2>/dev/null; grep -hoE 'v_wmma[a-z0-9_]*' *-gfx1201*.s 2>/dev/null | sort | uniq -c")
res["fp8_asm"] = out.strip()[:600]
print("FP8 ASM:", res["fp8_asm"], flush=True)

rc, out = sh("rm -f call_wmma_f16-*.s; /opt/rocm/bin/hipcc -O2 --offload-arch=gfx1201 "
             "--save-temps=cwd -c call_wmma_f16.cpp -o call_wmma_f16.o 2>&1 | head -3; "
             "grep -hoE 'v_wmma[a-z0-9_]*' call_wmma_f16-*-gfx1201*.s 2>/dev/null | sort | uniq -c")
res["f16_asm"] = out.strip()[:400]
print("F16 ASM:", res["f16_asm"], flush=True)

rc, out = sh("rm -f call_udot4-*.s call_cvt_pk_fp8-*.s call_cvt_sr_fp8-*.s; "
             "/opt/rocm/bin/hipcc -O2 --offload-arch=gfx1201 --save-temps=cwd -c call_udot4.cpp -o call_udot4.o 2>&1 | head -2; "
             "/opt/rocm/bin/hipcc -O2 --offload-arch=gfx1201 --save-temps=cwd -c call_cvt_pk_fp8.cpp -o call_cvt_pk_fp8.o 2>&1 | head -2; "
             "/opt/rocm/bin/hipcc -O2 --offload-arch=gfx1201 --save-temps=cwd -c call_cvt_sr_fp8.cpp -o call_cvt_sr_fp8.o 2>&1 | head -2; "
             "grep -hoE 'v_dot[a-z0-9_]*|v_cvt[a-z0-9_]*' call_udot4-*-gfx1201*.s call_cvt_pk_fp8-*-gfx1201*.s call_cvt_sr_fp8-*-gfx1201*.s 2>/dev/null | sort | uniq -c")
res["dot_cvt_asm"] = out.strip()[:600]
print("DOT/CVT ASM:", res["dot_cvt_asm"], flush=True)

with open(os.path.join(OUT, "s1_exposure_r6.json"), "w") as f:
    json.dump(res, f, indent=1)
beat("round 6 complete")
