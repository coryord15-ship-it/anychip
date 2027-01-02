#!/usr/bin/env python3
import subprocess
def run(c,t=900):
    try:
        r=subprocess.run(c,shell=True,capture_output=True,text=True,timeout=t); return (r.stdout+r.stderr).strip()
    except Exception as e: return f"ERR {e}"
print(run(r"""cat > /tmp/gt2.cpp <<'EOF'
#include <hip/hip_runtime.h>
#include <rocrand/rocrand.h>
#include <cstdio>
#include <cstdlib>
int main(int argc,char**argv){int t=atoi(argv[1]); hipSetDevice(1); float*d; hipMalloc(&d,4096*sizeof(float)); rocrand_generator g; auto cs=rocrand_create_generator(&g,(rocrand_rng_type)t); printf("TYPE %d CREATE st=%d ",t,(int)cs); fflush(stdout); if(cs) return 0; if(t<500) printf("SEED st=%d ",(int)rocrand_set_seed(g,42)); printf("GEN "); fflush(stdout); auto s=rocrand_generate_uniform(g,d,4096); printf("st=%d sync=%d\n",(int)s,(int)hipDeviceSynchronize()); return 0;}
EOF
/opt/rocm/bin/hipcc -O2 --offload-arch=gfx1010 -I~/rocrand-gfx1010-install/include -o /tmp/gt2 /tmp/gt2.cpp -L~/rocrand-gfx1010-install/lib -lrocrand -Wl,-rpath,~/rocrand-gfx1010-install/lib 2>&1 | tail -1
for t in 400 401 402 403 404 405 406 407 501 502 503; do timeout 60 /tmp/gt2 $t; echo "  rc=$?"; done"""))
print("[done] types")
