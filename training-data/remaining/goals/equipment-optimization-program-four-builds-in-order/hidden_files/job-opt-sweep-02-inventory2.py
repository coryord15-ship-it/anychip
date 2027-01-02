#!/usr/bin/env python3
import os, subprocess, time, json
os.environ.setdefault("OMP_NUM_THREADS","8")
try: os.nice(10)
except: pass
def out(s=""): print(s, flush=True)
def hb(m=""): out(f"[hb] {time.strftime('%H:%M:%S')} {m}")
def run(cmd, timeout=600):
    try:
        r=subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return r.returncode, (r.stdout or "")+(r.stderr or "")
    except Exception as e: return -9, f"ERR {e}"
hb("inventory2")
rc,o=run("cat ~/joe-link/opt-sweep-phases.json; echo ===PLAN===; cat ~/joe-link/opt-plan-phases.json")
out("PHASES "+o[:6000])
rc,o=run("ls /opt/rocm/include/; echo ---HIPINCLUDE---; ls /opt/rocm/include/hip/ 2>/dev/null | head -30; echo ---CMAKE---; ls /opt/rocm/lib/cmake/")
out("INCLUDE "+o[:6000])
rc,o=run(r"""
mkdir -p ~/sweep
for f in librccl.so libhiptensor.so libhipsparse.so libhipsparselt.so librpp.so librocfft.so librocsolver.so librocalution_hip.so librocalution.so libmigraphx_c.so libopenvx.so librocroller.so libhipfftw.so; do
  p=/opt/rocm/lib/$f
  if [ -e "$p" ]; then
    tgt=$(readlink -f "$p")
    c1010=$(strings "$tgt" 2>/dev/null | grep -c -w gfx1010); c1201=$(strings "$tgt" 2>/dev/null | grep -c -w gfx1201); c1036=$(strings "$tgt" 2>/dev/null | grep -c -w gfx1036); c1030=$(strings "$tgt" 2>/dev/null | grep -c -w gfx1030)
    echo "ARCHSTR $f -> $tgt size=$(stat -c%s $tgt) gfx1010=$c1010 gfx1201=$c1201 gfx1036=$c1036 gfx1030=$c1030"
  else echo "ARCHSTR $f MISSING"; fi
done
""", timeout=1500)
out("ARCH2 "+o[:4000])
hb("arch2 done")
rc,o=run(r"""
for d in rocprim rocthrust hipcub rocwmma composable_kernel composablekernel ck_tile rccl rocshmem hipdnn rocjpeg rocdecode rpp hiptensor hipsparse hipsparselt rocalution migraphx mivisionx; do echo "HDR $d: $(ls -d /opt/rocm/include/$d 2>/dev/null || echo NO) $(ls /opt/rocm/include/$d 2>/dev/null | head -3 | tr '\n' ' ')"; done
echo ---; ls /opt/rocm/include/rocprim 2>/dev/null | head; ls /opt/rocm/include/rocthrust 2>/dev/null | head -5; ls /opt/rocm/include/hipcub 2>/dev/null | head; ls /opt/rocm/include/rocwmma 2>/dev/null | head; ls /opt/rocm/include/composable_kernel 2>/dev/null | head -3; ls /opt/rocm/lib/libck* /opt/rocm/lib/libdevice* 2>/dev/null; find /opt/rocm -iname '*rocshmem*' -o -iname '*rocjpeg*' -o -iname '*rocdecode*' -o -iname '*hipdnn*' 2>/dev/null | head -20; echo ---JPEGDEC-SHARE---; ls /opt/rocm/share/rccl 2>/dev/null; ls /opt/rocm/include/rccl* 2>/dev/null; ls /opt/rocm/include/ | grep -i -E 'rccl|nccl'
""", timeout=300)
out("HDRS "+o[:6000])
rc,o=run("ls ~/src/rocm-libraries/projects/; echo ---MONO-OTHER---; ls ~/src/rocm-libraries/ | head -30; find ~/src/rocm-libraries -maxdepth 2 -iname '*rccl*' -o -maxdepth 2 -iname '*jpeg*' -o -maxdepth 2 -iname '*decode*' 2>/dev/null | head; ls ~/*-install -d 2>/dev/null")
out("SRC2 "+o[:4000])
out("[done] sweep-inventory2")
