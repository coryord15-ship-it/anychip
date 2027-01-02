#!/usr/bin/env python3
# rocJPEG/rocDecode job 07d: rocJPEG grade runs only (caller binary already
# built by job 07c). Per card, arch-asserted: decode 3 JPEGs (synthetic 4:4:4,
# synthetic 4:2:0, repo photo mug_420 3840x2160) and diff vs PIL references.
import os, subprocess
os.environ.setdefault("OMP_NUM_THREADS", "8")
try: os.nice(10)
except Exception: pass
def out(s=""): print(s, flush=True)
def hb(s): print(f"[hb] {s}", flush=True)
def run(cmd, timeout=600, env=None):
    e = dict(os.environ); e.update(env or {})
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, executable="/bin/bash", env=e)
        return r.returncode, ((r.stdout or "") + (r.stderr or "")).strip()
    except Exception as ex:
        return -9, f"ERR {ex}"
rc, o = run("ls -la ~/rocjpeg-grade-bin ~/rocjpeg-grade/*.jpg ~/rocjpeg-grade/*.ppm 2>&1 | head -10")
out("== artifacts ==\n" + o)
PFX = "~/rocjpeg-install"
for vis, arch in (("0", "gfx1201"), ("1", "gfx1010")):
    for name, jpg in (("synth444", "~/rocjpeg-grade/synth444.jpg"),
                      ("synth420", "~/rocjpeg-grade/synth420.jpg"),
                      ("mug420", "~/src/rocJPEG/data/images/mug_420.jpg")):
        hb(f"grade {arch} {name}")
        outp = f"~/rocjpeg-grade/{name}-{arch}.ppm"
        rc, o = run(f"~/rocjpeg-grade-bin {arch} {jpg} {outp} 2>&1", env={"HIP_VISIBLE_DEVICES": vis, "LD_LIBRARY_PATH": PFX + "/lib:/opt/rocm/lib"})
        out(f"rc={rc}\n" + o)
        ref = "~/rocjpeg-grade/" + ("mug420.ppm" if name == "mug420" else f"{name}.ppm")
        if rc == 0:
            rc, o = run(f"python3 ~/rocjpeg-cmp.py {outp} {ref}")
            out(o)
out("[done] rocjpeg-07d-grade")
