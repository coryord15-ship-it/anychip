#!/usr/bin/env python3
import os, subprocess, json
os.environ.setdefault("OMP_NUM_THREADS","8")
try: os.nice(10)
except: pass
def out(s=""): print(s, flush=True)
def hb(s): print(f"[hb] {s}", flush=True)
def run(cmd, timeout=900, env=None):
    e=dict(os.environ); e.update(env or {})
    try:
        r=subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, executable="/bin/bash", env=e)
        return r.returncode, (r.stdout or "")+(r.stderr or "")
    except Exception as ex: return -9, f"ERR {ex}"
PH="~/joe-link/opt-hiptensor-phases.json"
def phase_update(fn):
    try:
        d=json.load(open(PH)); fn(d); json.dump(d, open(PH,"w"), indent=1)
    except Exception as ex: out(f"PHASE_UPDATE_ERR {ex}")
def set_item(d, prefix, state=None, note=None):
    for it in d["items"]:
        if it["name"].startswith(prefix):
            if state: it["state"]=state
            if note is not None: it["note"]=note
hb("box phases: install=done, probe=running")
phase_update(lambda d: (set_item(d,"Install to side prefix","done","Installed: ~/hiptensor-gfx1201-1036-install (159M), libhiptensor.so.0.1 = 166,290,952 B. Stock /opt/rocm untouched: sha256 1709c4fe... identical before/after; tree clean (job opt-htbuild-03-install)"), set_item(d,"Load probe per chip","running")))
SRC=r'''
#include <hip/hip_runtime.h>
#include <dlfcn.h>
#include <cstdio>
#include <cstring>
typedef int (*create_fn)(void**);
int main(int argc, char** argv){
  const char* want = argv[1]; const char* lib = argv[2];
  printf("MAIN_START want=%s\n", want); fflush(stdout);
  int n=0; hipGetDeviceCount(&n); printf("DEVICES %d\n", n);
  hipDeviceProp_t p; hipGetDeviceProperties(&p, 0);
  printf("DEV0 %s arch=%s\n", p.name, p.gcnArchName); fflush(stdout);
  if (!strstr(p.gcnArchName, want)) { printf("ARCH_MISMATCH\n"); return 7; }
  void* h = dlopen(lib, RTLD_NOW);
  printf("DLOPEN_RET %p err=%s\n", h, h?"(null)":dlerror()); fflush(stdout);
  if (!h) { printf("LOAD_FAIL\n"); return 2; }
  printf("LOAD_OK\n"); fflush(stdout);
  dlerror();
  void* sym = dlsym(h, "hiptensorCreate");
  printf("SYM_create %p err=%s\n", sym, sym?"(null)":dlerror()); fflush(stdout);
  if (sym) {
    void* handle=nullptr; int st=((create_fn)sym)(&handle);
    printf("CREATE st=%d handle=%p\n", st, handle); fflush(stdout);
    void* dsym = dlsym(h, "hiptensorDestroy");
    if (dsym && handle) { int st2=((create_fn)dsym)(handle); printf("DESTROY st=%d\n", st2); }
  }
  printf("MAIN_END\n"); fflush(stdout);
  return 0;
}
'''
hb("write + compile probe")
rc,o=run("mkdir -p ~/htprobe && cat > ~/htprobe/probe.cpp <<'EOF'\n"+SRC+"\nEOF\n/opt/rocm/bin/hipcc -O2 -o ~/htprobe/probe ~/htprobe/probe.cpp -ldl 2>&1 | head -20; echo COMPILE_RC=${PIPESTATUS[0]}; ls -la ~/htprobe/")
out(o[-1200:])
LIB="~/hiptensor-gfx1201-1036-install/lib/libhiptensor.so"
results={}
for want,vis in [("gfx1201","0"),("gfx1036","2")]:
    hb(f"probe {want} (HIP_VISIBLE_DEVICES={vis})")
    rc,o=run(f"~/htprobe/probe {want} {LIB}", timeout=300, env={"HIP_VISIBLE_DEVICES":vis})
    out(f"--- {want} rc={rc} ---\n"+o[-1500:])
    results[want]=("LOAD_OK" in o, "CREATE st=0" in o, rc)
hb("box phases: probe results")
note=f"gfx1201: load_ok={results['gfx1201'][0]} create_ok={results['gfx1201'][1]} rc={results['gfx1201'][2]}; gfx1036: load_ok={results['gfx1036'][0]} create_ok={results['gfx1036'][1]} rc={results['gfx1036'][2]} (job opt-htbuild-04-probe)"
phase_update(lambda d: set_item(d,"Load probe per chip","done",note))
out("PROBE_SUMMARY "+json.dumps(results))
out("[done] htbuild-probe")
