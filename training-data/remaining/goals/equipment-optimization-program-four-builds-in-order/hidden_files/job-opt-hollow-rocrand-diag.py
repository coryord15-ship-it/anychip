#!/usr/bin/env python3
import subprocess
def run(c,t=120):
    try:
        r=subprocess.run(c,shell=True,capture_output=True,text=True,timeout=t); return (r.stdout+r.stderr).strip()
    except Exception as e: return f"ERR {e}"
print("CACHE", run("grep -E 'GPU_TARGETS|AMDGPU' ~/rocrand-gfx1010-build/CMakeCache.txt"))
print("FLAGS", run("grep -rn 'offload-arch\\|gfx' ~/rocrand-gfx1010-build/library/CMakeFiles/rocrand.dir/flags.make 2>/dev/null | head; grep -rn 'offload' ~/rocrand-gfx1010-build/CMakeFiles/*.dir/* 2>/dev/null | head -3; grep -m3 'gfx' ~/hollow-libs/rocrand-build.log"))
print("STRINGS", run("strings ~/rocrand-gfx1010-install/lib/librocrand.so.1.1 | grep -c gfx1010; strings ~/rocrand-gfx1010-install/lib/librocrand.so.1.1 | grep -c gfx1030; /opt/rocm/bin/roc-obj-ls ~/rocrand-gfx1010-install/lib/librocrand.so.1.1 2>/dev/null | head -20"))
print("LINK", run("ldd ~/hollow-libs/grade-rocrand/rand | grep -i rand; ldd ~/rocrand-gfx1010-install/lib/librocrand.so.1.1 | head"))
print("GEN_TEST", run("cat > /tmp/gt.cpp <<'EOF'\n#include <hip/hip_runtime.h>\n#include <rocrand/rocrand.h>\n#include <cstdio>\n#include <cstring>\nint main(int argc,char**argv){int t=atoi(argv[1]); hipSetDevice(1); hipDeviceProp_t p; hipGetDeviceProperties(&p,1); printf(\"DEV %s\\n\",p.name); float*d; hipMalloc(&d,1024*sizeof(float)); rocrand_generator g; printf(\"TYPE %d CREATE st=%d\\n\",t,(int)rocrand_create_generator(&g,(rocrand_rng_type)t)); printf(\"SEED st=%d\\n\",(int)rocrand_set_seed(g,42)); printf(\"GEN...\"); fflush(stdout); rocrand_status s=rocrand_generate_uniform(g,d,1024); printf(\" st=%d sync=%d\\n\",(int)s,(int)hipDeviceSynchronize()); return 0;}\nEOF\n/opt/rocm/bin/hipcc -O2 --offload-arch=gfx1010 -I~/rocrand-gfx1010-install/include -o /tmp/gt /tmp/gt.cpp -L~/rocrand-gfx1010-install/lib -lrocrand -Wl,-rpath,~/rocrand-gfx1010-install/lib 2>&1 | tail -2; for t in 1 2 3 4 5 6 7 8 9 10 11; do echo \"== type $t ==\"; timeout 60 /tmp/gt $t; echo rc=$?; done", t=600))
print("[done] rocrand-diag")
