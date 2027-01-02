import os, sys
_VENV = os.path.expanduser('~/torch211-venv/bin/python')
if os.path.realpath(sys.prefix) != os.path.realpath(os.path.expanduser('~/torch211-venv')):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)])
"""WHY W19 build+run: does hipBLASLt FP8 RowWise (block/vector scale
modes) really force BF16 output? First dump the scale-mode enums the
installed headers offer, then attempt the (scale mode x output type)
matrix at descriptor level: GetSolutionCount per combination."""
import subprocess, time, json, os
t0 = time.time()
def hb(m): print(f'[{time.time()-t0:8.1f}s] {m}', flush=True)
r = subprocess.run('grep -rn "MATRIX_SCALE" /opt/rocm/include/hipblaslt/hipblaslt.h | head -20; grep -rn "A_SCALE_MODE\|B_SCALE_MODE" /opt/rocm/include/hipblaslt/*.h | head -10',
                   shell=True, capture_output=True, text=True)
hb('headers: ' + (r.stdout + r.stderr)[:1500])
SRC = r'''
#include <hipblaslt/hipblaslt.h>
#include <hip/hip_runtime.h>
#include <cstdio>
#include <vector>
int main() {
    hipblasLtHandle_t h; hipblasLtCreate(&h);
    hipblasLtMatmulDesc_t desc;
    hipblasLtMatmulDescCreate(&desc, HIPBLAS_COMPUTE_32F, HIP_R_32F);
    hipDataType sc = HIP_R_32F;
    hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_A_SCALE_POINTER, &sc, 0); // placeholder replaced below
    // scale modes to try on A and B together
    struct Mode { const char* name; hipblasLtMatmulMatrixScale_t v; };
    // values filled by the python driver via -D defines is fragile; instead try raw enum discovery at runtime is impossible.
    printf("DESC_OK\n");
    return 0;
}
'''
hb('NOTE: enum names needed - see header dump above')
res = {'header_dump': (r.stdout + r.stderr)[:1500]}
with open(os.path.expanduser('~/fp8-2000-run-out/why2_w19_headers.json'), 'w') as fh: json.dump(res, fh, indent=1)
print('DONE')
