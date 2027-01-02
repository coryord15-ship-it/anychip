#!/usr/bin/env python3
import os, subprocess, time, json, glob
os.environ.setdefault("OMP_NUM_THREADS","8")
try: os.nice(10)
except: pass
def out(s=""): print(s, flush=True)
def hb(m=""): out(f"[hb] {time.strftime('%H:%M:%S')} {m}")
def run(cmd, timeout=300):
    try:
        r=subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return r.returncode, (r.stdout or "")+(r.stderr or "")
    except Exception as e: return -9, f"ERR {e}"
def flip(fname, idx, state, note):
    p=f"~/joe-link/{fname}"
    try:
        d=json.load(open(p)); d["items"][idx]["state"]=state; d["items"][idx]["note"]=note; d["updated"]=time.strftime("%Y-%m-%dT%H:%M:%S"); json.dump(d, open(p,"w"), indent=1); out(f"FLIP {fname}[{idx}]={state}")
    except Exception as e: out(f"FLIP_ERR {fname} {idx} {e}")
hb("sweep inventory start")
# flip plan build5 running (item index 5 in opt-plan-phases? verify structure first)
for f in ["opt-plan-phases.json","opt-sweep-phases.json"]:
    rc,o=run(f"cat ~/joe-link/{f}")
    out(f"PHASEFILE {f}: {o[:3000]}")
flip("opt-sweep-phases.json",0,"running","Inventory running: enumerating /opt/rocm libs not covered by Lane2/BLAS")
rc,o=run("cat /opt/rocm/.info/version 2>/dev/null; ls /opt/rocm; echo ---LIB---; ls /opt/rocm/lib/*.so* 2>/dev/null | head -n 300; echo ---LIBDIRS---; ls -d /opt/rocm/lib/*/ 2>/dev/null; echo ---INCLUDE---; ls /opt/rocm/include; echo ---CMAKE---; ls /opt/rocm/lib/cmake 2>/dev/null")
out("INVENTORY1 "+o[:12000])
hb("lib list done")
rc,o=run("ls /opt/rocm/lib/ | wc -l; du -sh /opt/rocm/lib/*.so.* 2>/dev/null | sort -k2; echo ---SHARE---; ls /opt/rocm/share 2>/dev/null; ls /opt/rocm/bin | head -n 80")
out("INVENTORY2 "+o[:12000])
hb("sizes done")
# strings arch counts for every candidate lib
libs=["rccl","rocjpeg","rocdecode","rocprim","rocthrust","hipcub","hiptensor","rocwmma","rpp","hipsparse","rocsolver","rocfft","hipsolver","hipfft","composable_kernel","rocshmem","hipdnn","miopen","rocsparse","rocrand","rocblas","hipblas","hipblaslt","hipblas-common","rocprofiler","roctracer","hip","amdhip64","hsa-runtime64","rocm_smi","MIOpen","hipfft","rocwmma","hipcub","rccl","rpp","ppx","rocdecode","rocjpeg","rocblas","hipdnn-frontend"]
rc,o=run("ls /opt/rocm/lib/lib*.so 2>/dev/null")
out("SONAMES "+o[:8000])
# per-file arch strings
rc,o=run(r"""
for f in /opt/rocm/lib/lib*.so.*; do
  case "$f" in *.so.*.*) continue;; esac
  c1010=$(strings "$f" 2>/dev/null | grep -c -w gfx1010); c1201=$(strings "$f" 2>/dev/null | grep -c -w gfx1201); c1036=$(strings "$f" 2>/dev/null | grep -c -w gfx1036); c1030=$(strings "$f" 2>/dev/null | grep -c -w gfx1030)
  sz=$(stat -c%s "$f" 2>/dev/null)
  echo "ARCHSTR $f size=$sz gfx1010=$c1010 gfx1201=$c1201 gfx1036=$c1036 gfx1030=$c1030"
done
""", timeout=1200)
out("ARCHSTRINGS "+o[:15000])
hb("arch strings done")
rc,o=run("ls ~/src/ 2>/dev/null; ls ~/src/rocm-libraries/projects/ 2>/dev/null; ls ~/src/rocm-libraries-1010lt/projects/ 2>/dev/null; echo ---OTHER SRC---; ls -d ~/src/*/ 2>/dev/null; find ~ -maxdepth 2 -iname '*composable*' -o -maxdepth 2 -iname '*rccl*' -o -maxdepth 2 -iname '*rocdecode*' -o -maxdepth 2 -iname '*rocjpeg*' 2>/dev/null | head -20; python3 -c 'import PIL, numpy; print(\"PIL\", PIL.__version__, \"numpy\", numpy.__version__)' 2>&1; which ffmpeg convert cjpeg djpeg 2>&1; ls /usr/include/jpeglib.h 2>&1; ls /opt/rocm/include/rocjpeg /opt/rocm/include/rocdecode /opt/rocm/include/rpp /opt/rocm/include/hipdnn* 2>&1 | head -40")
out("SRCANDTOOLS "+o[:8000])
rc,o=run("for a in 0000:07:00.0 0000:07:00.1; do echo $a $(cat /sys/bus/pci/devices/$a/power/control); done; /opt/rocm/bin/rocminfo 2>/dev/null | grep -E 'Name:|Marketing Name|gfx' | head -40")
out("DEVICES "+o[:4000])
out("[done] sweep-inventory")
