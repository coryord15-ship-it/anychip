#!/usr/bin/env python3
"""rocm_doctor.py - one-command ROCm health check for consumer AMD cards.

Built Dec 11, 2026 from the seven-seat AI panel's convergent advice: the
static readiness checker says whether a target COULD work; the doctor says
whether THIS machine works right now - devices enumerated, permissions,
per-library smoke tests that actually run kernels, and a clock-state
validator that loads the card for ~45 s and reports whether it holds its
boost clocks (the measurement every panel seat asked for).

Sections: system, devices, permissions, targets (via gfx_target_check2.py
when present), smokes (HIP + comgr/RTC, rocBLAS correctness, hipBLASLt),
clocks (sustained-load validator). --json for machines, --bundle out.zip
writes a diagnostic bundle (doctor JSON + raw rocminfo/rocm-smi output).

Exit 0 = no failures, 1 = at least one failure, 2 = bad input.
Stdlib only. Run it ON the machine with the GPUs.
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import zipfile

PASS, FAIL, UNKNOWN = "pass", "fail", "unknown"

# --- lib_adapters wiring (Dec 11 check-in increment) -----------------------
# The doctor's library smokes call version-specific APIs. lib_adapters
# probes (version, exported symbols) -> handler; an UNKNOWN adapter verdict
# means the smoke is reported UNKNOWN instead of being run against a call
# form this ROCm version may not have. No adapter entry -> smoke runs as
# before. lib_adapters is optional at import time so the doctor still runs
# standalone; without it every adapter verdict is UNKNOWN.
try:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import lib_adapters as _lib_adapters
except Exception:  # pragma: no cover - standalone copy without the module
    _lib_adapters = None

# answers.py: user-supplied library locations from a config file (never a
# prompt — the project owner's Dec 11, 2026 ruling). When a library's .so is missing from
# the ROCm lib dir, the probe retries at the config-supplied location and
# the evidence carries the provenance. Optional, same as lib_adapters.
try:
    import answers as _answers_mod
except Exception:  # pragma: no cover - standalone copy without the module
    _answers_mod = None

_ANSWERS = None  # loaded lazily by _answers(); main() may pin a file


def _answers():
    global _ANSWERS
    if _ANSWERS is None:
        _ANSWERS = _answers_mod.load_answers() if _answers_mod else {}
    return _ANSWERS

LIB_FILES = {
    "hipblaslt": "libhipblaslt.so",
    "rocsparse": "librocsparse.so",
    "miopen": "libMIOpen.so",
}
# smoke mode -> library whose adapter gates it
ADAPTER_FOR_SMOKE = {"lt": "hipblaslt", "sparse": "rocsparse", "miopen": "miopen"}


def read_rocm_version(rocm):
    for cand in (os.path.join(rocm, ".info", "version"),
                 os.path.join(rocm, ".info", "version.txt")):
        try:
            with open(cand) as f:
                v = f.read().strip().splitlines()
            if v:
                return v[0].strip()
        except OSError:
            continue
    return None


def extract_symbols(lib_path):
    """Exported defined symbols of a shared object via nm -D; [] on any error."""
    if not lib_path or not os.path.isfile(lib_path):
        return []
    rc, out = run(f"nm -D --defined-only {lib_path} 2>/dev/null", timeout=60)
    if rc != 0:
        return []
    syms = []
    for line in out.splitlines():
        parts = line.split()
        if len(parts) >= 3:
            syms.append(parts[-1].split("@")[0])
        elif len(parts) == 2 and parts[0] in ("T", "W", "B", "D"):
            syms.append(parts[-1].split("@")[0])
    return syms


def probe_library(rocm, library, version=None, symbols=None):
    """Adapter verdict for one library. version/symbols are injectable for
    local (GPU-free) tests; on a real box they are probed from the tree."""
    if _lib_adapters is None:
        return {"library": library, "status": "unknown", "handler": None,
                "evidence": "lib_adapters.py not found alongside the doctor"}
    if version is None:
        version = read_rocm_version(rocm)
    via = None
    if symbols is None:
        lib_file = LIB_FILES.get(library)
        stock = os.path.join(rocm, "lib", lib_file) if lib_file else None
        symbols = extract_symbols(stock)
        if not symbols and _answers_mod is not None:
            alt = _answers_mod.so_path(_answers_mod.answer_for(_answers(), library),
                                       lib_file) if lib_file else None
            if alt and alt != stock:
                alt_symbols = extract_symbols(alt)
                if alt_symbols:
                    symbols, via = alt_symbols, alt
    verdict = _lib_adapters.select(library, version, symbols)
    if via:
        verdict = dict(verdict)
        verdict["evidence"] = (verdict.get("evidence", "") +
                               f" (library located via user-supplied config: {via})").strip()
    return verdict


def section_adapters(rocm):
    out = {}
    for lib in LIB_FILES:
        v = probe_library(rocm, lib)
        out[lib] = {"status": PASS if v.get("status") == "known" else UNKNOWN,
                    "handler": v.get("handler"),
                    "evidence": v.get("evidence", "")}
    return out


def smoke_dispatch(mode, adapters):
    """Return (run_it, evidence) for a smoke mode given adapter verdicts.
    adapters=None (or no entry for the mode's library) -> run as before.
    A known adapter -> run, naming the handler. Unknown -> do not run."""
    lib = ADAPTER_FOR_SMOKE.get(mode)
    if lib is None or not adapters or lib not in adapters:
        return True, None
    entry = adapters[lib]
    if entry.get("status") == PASS or entry.get("handler"):
        return True, f"adapter {entry.get('handler')}: {entry.get('evidence', '')}"
    return False, f"adapter unknown for {lib}: {entry.get('evidence', '')}"


# --- gotchas wiring ---------------------------------------------------------
# gotchas.yaml holds proven, box-observed rules (see that file for evidence
# and retire conditions). The doctor evaluates only predicates that can be
# decided from the live environment it can actually see: enumerated gfx
# targets, process environment, and the ROCm version. Predicates needing
# context the doctor does not have (e.g. a model's placement / size class)
# are reported UNKNOWN / not-evaluable, never guessed as clear or triggered.
# Stdlib only: the YAML subset used by gotchas.yaml (a rules list with
# scalar fields and one inline flow-style predicate mapping) is parsed here.
GOTCHAS_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "gotchas.yaml")


def _parse_flow_map(text):
    out = {}
    text = text.strip().strip("{}").strip()
    if not text:
        return out
    for part in text.split(","):
        if ":" not in part:
            continue
        k, v = part.split(":", 1)
        out[k.strip()] = v.strip().strip('"').strip("'")
    return out


def load_gotchas(path=None):
    """Return list of rule dicts from gotchas.yaml, or None if unreadable."""
    path = path or GOTCHAS_FILE
    try:
        lines = open(path).read().splitlines()
    except OSError:
        return None
    rules, cur = [], None
    for raw in lines:
        line = raw.rstrip()
        stripped = line.strip()
        if stripped.startswith("- id:"):
            if cur:
                rules.append(cur)
            cur = {"id": stripped.split(":", 1)[1].strip()}
        elif cur is not None and ":" in stripped and not stripped.startswith("#"):
            k, v = stripped.split(":", 1)
            k, v = k.strip(), v.strip()
            if k == "predicate":
                cur["predicate"] = _parse_flow_map(v)
            elif k in ("title", "severity", "evidence", "fallback", "retire_when"):
                cur[k] = v.strip('"')
    if cur:
        rules.append(cur)
    return rules


def _version_tuple(v):
    parts = re.findall(r"\d+", str(v or ""))
    if not parts:
        return None
    return tuple(int(x) for x in parts[:3])


def _version_ge(v, floor):
    a, b = _version_tuple(v), _version_tuple(floor)
    if a is None or b is None:
        return None
    return (a + (0,) * 3)[:3] >= (b + (0,) * 3)[:3]


def evaluate_gotcha(rule, context):
    """Evaluate one rule against context {targets, env, rocm_version}.
    Returns {id, status, triggered, evidence}. Status mapping: a triggered
    block rule -> FAIL, a triggered warn rule -> UNKNOWN (flagged, not a
    hard failure), a triggered info rule or a clear rule -> PASS, and a
    rule that cannot be decided from this context -> UNKNOWN."""
    pred = rule.get("predicate") or {}
    targets = context.get("targets") or set()
    env = context.get("env") or {}
    base = {"id": rule.get("id"), "severity": rule.get("severity"),
            "title": rule.get("title"), "fallback": rule.get("fallback")}
    # Predicates the live env cannot decide: placement / model size class.
    if "placement" in pred or "model_class" in pred:
        return {**base, "status": UNKNOWN, "triggered": None,
                "evidence": "not evaluable from live env: predicate needs placement/model context the doctor does not have"}
    gfx = pred.get("gfx")
    if gfx and gfx not in targets:
        return {**base, "status": UNKNOWN, "triggered": None,
                "evidence": f"target {gfx} not enumerated on this machine"}
    triggered = None
    detail = ""
    if "env_set" in pred:
        triggered = pred["env_set"] in env and bool(env.get(pred["env_set"]))
        detail = f"{pred['env_set']} {'is set' if triggered else 'is not set'}"
    elif "env_missing" in pred:
        triggered = pred["env_missing"] not in env or not env.get(pred["env_missing"])
        detail = f"{pred['env_missing']} {'is missing' if triggered else 'is set'}"
    elif "library" in pred and "rocm_version" in pred:
        spec = str(pred["rocm_version"])
        if spec.startswith(">="):
            ge = _version_ge(context.get("rocm_version"), spec[2:])
            if ge is None:
                return {**base, "status": UNKNOWN, "triggered": None,
                        "evidence": f"cannot parse ROCm version {context.get('rocm_version')!r}"}
            triggered = ge
            detail = f"ROCm {context.get('rocm_version')} {'>=' if ge else '<'} {spec[2:]} for {pred['library']}"
    if triggered is None:
        return {**base, "status": UNKNOWN, "triggered": None,
                "evidence": "predicate form not recognised by the doctor's evaluator"}
    if not triggered:
        return {**base, "status": PASS, "triggered": False,
                "evidence": f"clear: {detail}"}
    sev = (rule.get("severity") or "").lower()
    status = FAIL if sev == "block" else (UNKNOWN if sev == "warn" else PASS)
    return {**base, "status": status, "triggered": True,
            "evidence": f"triggered ({sev}): {detail} - {rule.get('evidence', '')} Fallback: {rule.get('fallback', '')}"[:300]}


def section_gotchas(context=None, path=None):
    rules = load_gotchas(path)
    if rules is None:
        return {"status": UNKNOWN, "rules": [],
                "evidence": "gotchas.yaml not found alongside the doctor"}
    if context is None:
        context = {"targets": set(), "env": dict(os.environ), "rocm_version": None}
    evaluated = [evaluate_gotcha(r, context) for r in rules]
    if any(r["status"] == FAIL for r in evaluated):
        status = FAIL
    elif any(r["triggered"] and (r.get("severity") or "").lower() == "warn" for r in evaluated):
        status = UNKNOWN
    else:
        status = PASS
    trig = [r["id"] for r in evaluated if r["triggered"]]
    return {"status": status, "rules": evaluated,
            "evidence": ("triggered: " + ", ".join(trig)) if trig else "no evaluable gotcha triggered"}


def run(cmd, timeout=120, env=None):
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, env=env)
        return p.returncode, (p.stdout + p.stderr)
    except Exception as e:
        return -1, f"ERR {e}"


SMOKE_SRC = r"""
#include <hip/hip_runtime.h>
#include <hip/hiprtc.h>
#include <rocblas/rocblas.h>
#include <hipblaslt/hipblaslt.h>
#include <cstdio>
#include <cstring>
#include <cmath>
#include <chrono>
__global__ void addone(float* x, int n){ int i = blockIdx.x*blockDim.x+threadIdx.x; if(i<n) x[i] += 1.0f; }
static float* dalloc(size_t n){ float* p=nullptr; if(hipMalloc(&p, n*sizeof(float))!=hipSuccess) return nullptr; return p; }
int mode_hip(const char* arch){
    int dev=-1; if(hipGetDevice(&dev)!=hipSuccess||dev<0){ printf("FAIL no device\n"); return 1; }
    float* d = dalloc(4096); if(!d){ printf("FAIL malloc\n"); return 1; }
    float h[4096]; for(int i=0;i<4096;i++) h[i]=i;
    hipMemcpy(d,h,sizeof h,hipMemcpyHostToDevice);
    addone<<<16,256>>>(d,4096);
    if(hipDeviceSynchronize()!=hipSuccess){ printf("FAIL kernel\n"); return 1; }
    hipMemcpy(h,d,sizeof h,hipMemcpyDeviceToHost);
    for(int i=0;i<4096;i++) if(h[i]!=i+1.0f){ printf("FAIL wrong value\n"); return 1; }
    const char* src = "extern \"C\" __global__ void k(float* x){ x[threadIdx.x] += 1.0f; }";
    hiprtcProgram prog; hiprtcCreateProgram(&prog, src, "k", 0, nullptr, nullptr);
    char opt[64]; snprintf(opt, sizeof opt, "--gpu-architecture=%s", arch);
    const char* opts[1] = { opt };
    if(hiprtcCompileProgram(prog, 1, opts) != HIPRTC_SUCCESS){ printf("FAIL hiprtc/comgr compile %s\n", arch); return 1; }
    printf("PASS hip kernel + hiprtc/comgr compile for %s\n", arch); return 0;
}
int mode_blas(){
    rocblas_handle h; if(rocblas_create_handle(&h)!=rocblas_status_success){ printf("FAIL handle\n"); return 1; }
    const int M=512,N=512,K=512; const float alpha=1.0f, beta=0.0f;
    float *a=dalloc(M*K), *b=dalloc(K*N), *c=dalloc(M*N);
    if(!a||!b||!c){ printf("FAIL malloc\n"); return 1; }
    float *ha=new float[M*K], *hb=new float[K*N], *hc=new float[M*N];
    for(int i=0;i<M*K;i++) ha[i]= (i%7)*0.25f - 0.5f;
    for(int i=0;i<K*N;i++) hb[i]= (i%5)*0.2f - 0.4f;
    hipMemcpy(a,ha,M*K*sizeof(float),hipMemcpyHostToDevice);
    hipMemcpy(b,hb,K*N*sizeof(float),hipMemcpyHostToDevice);
    if(rocblas_sgemm(h, rocblas_operation_none, rocblas_operation_none, M,N,K,&alpha,a,M,b,K,&beta,c,M)!=rocblas_status_success){ printf("FAIL sgemm call\n"); return 1; }
    hipDeviceSynchronize();
    hipMemcpy(hc,c,M*N*sizeof(float),hipMemcpyDeviceToHost);
    double maxerr=0; for(int i=0;i<M*N;i+=997){
        int r=i%M, col=i/M; double s=0; for(int k=0;k<K;k++) s += (double)ha[k*M+r]*hb[col*K+k];
        maxerr = fmax(maxerr, fabs(s - hc[i])); }
    printf(maxerr < 0.05 ? "PASS rocblas sgemm 512^3 maxerr %.4f\n" : "FAIL rocblas sgemm maxerr %.4f\n", maxerr);
    return maxerr < 0.05 ? 0 : 1;
}
int mode_lt(){
    hipblasLtHandle_t h; if(hipblasLtCreate(&h)!=HIPBLAS_STATUS_SUCCESS){ printf("FAIL handle\n"); return 1; }
    const int M=1024,N=1024,K=1024;
    hipblasLtMatrixLayout_t A,B,C,D; 
    hipblasLtMatrixLayoutCreate(&A, HIP_R_16F, K, M, K);
    hipblasLtMatrixLayoutCreate(&B, HIP_R_16F, N, K, N);
    hipblasLtMatrixLayoutCreate(&C, HIP_R_32F, N, M, N);
    hipblasLtMatrixLayoutCreate(&D, HIP_R_32F, N, M, N);
    hipblasLtMatmulDesc_t desc; hipblasLtMatmulDescCreate(&desc, HIPBLAS_COMPUTE_32F, HIP_R_32F);
    __half *a=nullptr,*b=nullptr; float *c=nullptr;
    hipMalloc(&a, M*K*sizeof(__half)); hipMalloc(&b, K*N*sizeof(__half)); hipMalloc(&c, M*N*sizeof(float));
    __half* ha = new __half[M*K]; for(int i=0;i<M*K;i++) ha[i] = __float2half((i%3)*0.5f);
    __half* hb = new __half[K*N]; for(int i=0;i<K*N;i++) hb[i] = __float2half((i%4)*0.25f);
    hipMemcpy(a, ha, M*K*sizeof(__half), hipMemcpyHostToDevice);
    hipMemcpy(b, hb, K*N*sizeof(__half), hipMemcpyHostToDevice);
    float alpha=1.0f, beta=0.0f;
    hipStream_t st=nullptr;
    hipblasLtMatmulPreference_t pref; hipblasLtMatmulPreferenceCreate(&pref);
    hipblasLtMatmulHeuristicResult_t hres; int ret=0;
    if(hipblasLtMatmulAlgoGetHeuristic(h, desc, A, B, C, D, pref, 1, &hres, &ret)!=HIPBLAS_STATUS_SUCCESS || ret<1){ printf("FAIL heuristic no algo\n"); return 1; }
    auto once = [&](){ return hipblasLtMatmul(h, desc, &alpha, a, A, b, B, &beta, c, C, c, D, &hres.algo, nullptr, 0, st); };
    if(once()!=HIPBLAS_STATUS_SUCCESS){ printf("FAIL matmul call\n"); return 1; }
    hipDeviceSynchronize();
    float* hc1 = new float[M*N]; hipMemcpy(hc1, c, M*N*sizeof(float), hipMemcpyDeviceToHost);
    if(once()!=HIPBLAS_STATUS_SUCCESS){ printf("FAIL matmul call 2\n"); return 1; }
    hipDeviceSynchronize();
    float* hc2 = new float[M*N]; hipMemcpy(hc2, c, M*N*sizeof(float), hipMemcpyDeviceToHost);
    for(int i=0;i<M*N;i++){ if(std::isnan(hc1[i]) || hc1[i]!=hc2[i]){ printf("FAIL nondeterministic or NaN at %d\n", i); return 1; } }
    printf("PASS hipblaslt matmul 1024^3 fp16->fp32, deterministic, finite\n"); return 0;
}
int mode_burn(int secs){
    rocblas_handle h; if(rocblas_create_handle(&h)!=rocblas_status_success){ printf("FAIL handle\n"); return 1; }
    const int M=4096,N=4096,K=4096; const float alpha=1.0f, beta=0.0f;
    float *a=dalloc((size_t)M*K), *b=dalloc((size_t)K*N), *c=dalloc((size_t)M*N);
    if(!a||!b||!c){ printf("FAIL malloc\n"); return 1; }
    auto t0 = std::chrono::steady_clock::now(); long iters=0;
    while(std::chrono::duration_cast<std::chrono::seconds>(std::chrono::steady_clock::now()-t0).count() < secs){
        rocblas_sgemm(h, rocblas_operation_none, rocblas_operation_none, M,N,K,&alpha,a,M,b,K,&beta,c,M); iters++; }
    hipDeviceSynchronize();
    printf("PASS burn %ld iters of 4096^3 sgemm in %ds\n", iters, secs); return 0;
}
int main(int argc, char** argv){
    if(argc<2){ printf("usage: smoke hip|blas|lt|burn [arch|secs]\n"); return 2; }
    if(!strcmp(argv[1],"hip")) return mode_hip(argc>2?argv[2]:"gfx1201");
    if(!strcmp(argv[1],"blas")) return mode_blas();
    if(!strcmp(argv[1],"lt")) return mode_lt();
    if(!strcmp(argv[1],"burn")) return mode_burn(argc>2?atoi(argv[2]):45);
    return 2;
}
"""


def section_system():
    rc, out = run("uname -sr; uptime -p 2>/dev/null; cat /opt/rocm/.info/version 2>/dev/null || cat /opt/rocm-7.2.4/.info/version 2>/dev/null; modinfo amdgpu 2>/dev/null | grep -E '^version' | head -1")
    lines = [l for l in out.strip().splitlines() if l.strip()]
    return {"status": UNKNOWN, "evidence": "; ".join(lines[:4])[:220]}


def section_devices():
    rc, out = run("/opt/rocm/bin/rocminfo 2>/dev/null || rocminfo")
    agents = re.findall(r"Name:\s+(gfx\d+)\s+.*?Compute Unit:\s+(\d+)", out, re.S)
    rc2, smi = run("rocm-smi --showproductname --showmeminfo vram 2>/dev/null | head -40")
    if agents:
        return {"status": PASS, "agents": [{"target": t, "cus": int(c)} for t, c in agents],
                "evidence": ", ".join(f"{t} ({c} CUs)" for t, c in agents)}
    return {"status": FAIL, "agents": [], "evidence": "rocminfo enumerated no gfx agents"}


def section_permissions(user):
    probs = []
    for dev in ("/dev/kfd",):
        if not os.path.exists(dev):
            probs.append(f"{dev} missing")
        elif not os.access(dev, os.R_OK | os.W_OK):
            probs.append(f"{dev} not rw for {user}")
    renders = [d for d in os.listdir("/dev/dri") if d.startswith("renderD")] if os.path.isdir("/dev/dri") else []
    if not renders:
        probs.append("no render nodes in /dev/dri")
    rc, groups = run(f"id -nG {user}")
    return {"status": FAIL if probs else PASS,
            "evidence": ("; ".join(probs) if probs else f"kfd + {len(renders)} render nodes accessible; groups: {groups.strip()[:80]}")}


def section_targets(checker, rocm, tree, targets, answers_path=None):
    if not checker or not os.path.isfile(checker):
        return {"status": UNKNOWN, "evidence": "gfx_target_check2.py not found alongside the doctor - static layer skipped"}
    results = {}
    for t in targets:
        cmd = f"python3 {checker} --target {t} --rocm-path {rocm} --json" + (f" --tree {tree}" if tree else " --mode binary") + (f" --answers {answers_path}" if answers_path else "")
        rc, out = run(cmd, timeout=180)
        try:
            rep = json.loads(out[out.index("{"):])
            results[t] = {"build_ship": rep["build_ship"], "layers": {l["name"]: l["status"] for l in rep["layers"]}}
        except Exception:
            results[t] = {"build_ship": "unparsed"}
    bad = [t for t, r in results.items() if r.get("build_ship") == "not-ready"]
    return {"status": FAIL if bad else PASS, "results": results,
            "evidence": ("not build/ship ready: " + ", ".join(bad)) if bad else "all enumerated targets build/ship ready"}


SMOKE2_SRC = r"""
#include <hip/hip_runtime.h>
#include <rocsparse/rocsparse.h>
#include <miopen/miopen.h>
#include <rccl/rccl.h>
#include <cstdio>
#include <cstring>
#include <cmath>
int mode_sparse(){
    rocsparse_handle h; if(rocsparse_create_handle(&h)!=rocsparse_status_success){ printf("FAIL handle\n"); return 1; }
    // 4x4 CSR: diag(1,2,3,4) plus (0,1)=5 -> y = A*x for x=(1,1,1,1) is (6,2,3,4)
    int rowptr[5] = {0,2,3,4,5}; int colind[5] = {0,1,1,2,3}; float vals[5] = {1,5,2,3,4};
    void *d_rp,*d_ci,*d_v,*d_x,*d_y;
    hipMalloc(&d_rp, 5*sizeof(int)); hipMalloc(&d_ci, 5*sizeof(int)); hipMalloc(&d_v, 5*sizeof(float));
    hipMalloc(&d_x, 4*sizeof(float)); hipMalloc(&d_y, 4*sizeof(float));
    float ones[4] = {1,1,1,1};
    hipMemcpy(d_rp, rowptr, 5*sizeof(int), hipMemcpyHostToDevice);
    hipMemcpy(d_ci, colind, 5*sizeof(int), hipMemcpyHostToDevice);
    hipMemcpy(d_v, vals, 5*sizeof(float), hipMemcpyHostToDevice);
    hipMemcpy(d_x, ones, 4*sizeof(float), hipMemcpyHostToDevice);
    float alpha=1.0f, beta=0.0f;
    rocsparse_spmat_descr mat; rocsparse_dnvec_descr vx, vy;
    rocsparse_create_csr_descr(&mat, 4, 4, 5, d_rp, d_ci, d_v, rocsparse_indextype_i32, rocsparse_indextype_i32, rocsparse_index_base_zero, rocsparse_datatype_f32_r);
    rocsparse_create_dnvec_descr(&vx, 4, d_x, rocsparse_datatype_f32_r);
    rocsparse_create_dnvec_descr(&vy, 4, d_y, rocsparse_datatype_f32_r);
    size_t bufsz=0;
    if(rocsparse_spmv(h, rocsparse_operation_none, &alpha, mat, vx, &beta, vy, rocsparse_datatype_f32_r, rocsparse_spmv_alg_default, rocsparse_spmv_stage_buffer_size, &bufsz, nullptr)!=rocsparse_status_success){ printf("FAIL spmv buffer query\n"); return 1; }
    void* dbuf=nullptr; hipMalloc(&dbuf, bufsz>4096?bufsz:4096); /* 7.2.4 staged SpMV rejects a null temp buffer even when bufsz==0 (invalid_pointer) — verified Dec 11, 2026 */
    if(rocsparse_spmv(h, rocsparse_operation_none, &alpha, mat, vx, &beta, vy, rocsparse_datatype_f32_r, rocsparse_spmv_alg_default, rocsparse_spmv_stage_compute, nullptr, dbuf)!=rocsparse_status_success){ printf("FAIL spmv call\n"); return 1; }
    hipDeviceSynchronize();
    float y[4]; hipMemcpy(y, d_y, 4*sizeof(float), hipMemcpyDeviceToHost);
    float want[4] = {6,2,3,4};
    for(int i=0;i<4;i++) if(fabsf(y[i]-want[i])>1e-5){ printf("FAIL spmv wrong value\n"); return 1; }
    printf("PASS rocsparse SpMV 4x4 vs CPU anchor\n"); return 0;
}
int mode_miopen(){
    miopenHandle_t h; if(miopenCreate(&h)!=miopenStatusSuccess){ printf("FAIL handle\n"); return 1; }
    miopenTensorDescriptor_t in, filt, out; miopenConvolutionDescriptor_t conv;
    miopenCreateTensorDescriptor(&in); miopenCreateTensorDescriptor(&filt); miopenCreateTensorDescriptor(&out);
    miopenCreateConvolutionDescriptor(&conv);
    miopenSet4dTensorDescriptor(in, miopenFloat, 1, 3, 16, 16);
    miopenSet4dTensorDescriptor(filt, miopenFloat, 8, 3, 3, 3);
    miopenInitConvolutionDescriptor(conv, miopenConvolution, 1, 1, 1, 1, 1, 1);
    int n=0,c=0,hh=0,w=0; miopenGetConvolutionForwardOutputDim(conv, in, filt, &n,&c,&hh,&w);
    miopenSet4dTensorDescriptor(out, miopenFloat, n, c, hh, w);
    float *dx,*dw,*dy; hipMalloc(&dx, 3*16*16*sizeof(float)); hipMalloc(&dw, 8*3*3*3*sizeof(float)); hipMalloc(&dy, (size_t)n*c*hh*w*sizeof(float));
    miopenConvAlgoPerf_t perf[4]; int found=0;
    miopenStatus_t st = miopenFindConvolutionForwardAlgorithm(h, in, dx, filt, dw, conv, out, dy, 4, &found, perf, nullptr, 0, false);
    if(st!=miopenStatusSuccess || found<1){ printf("FAIL find algo (status %d, found %d)\n", (int)st, found); return 1; }
    printf("PASS miopen conv fwd: %d algo(s), first algo enum %d\n", found, (int)perf[0].fwd_algo); return 0;
}
int mode_rccl(){
    ncclUniqueId id; if(ncclGetUniqueId(&id)!=ncclSuccess){ printf("FAIL unique id\n"); return 1; }
    ncclComm_t comm; ncclResult_t r = ncclCommInitRank(&comm, 1, id, 0);
    if(r!=ncclSuccess){ printf("FAIL comm init single rank\n"); return 1; }
    int count=-1; ncclCommCount(comm, &count); ncclCommDestroy(comm);
    printf("PASS rccl single-process init, device count %d\n", count); return 0;
}
int main(int argc, char** argv){
    if(argc<2) return 2;
    if(!strcmp(argv[1],"sparse")) return mode_sparse();
    if(!strcmp(argv[1],"miopen")) return mode_miopen();
    if(!strcmp(argv[1],"rccl")) return mode_rccl();
    return 2;
}
"""


def build_smoke(rocm, primary="gfx1201"):
    hipcc = None
    for cand in (f"{rocm}/bin/hipcc", "hipcc"):
        if shutil.which(cand) or os.path.isfile(cand):
            hipcc = cand; break
    if not hipcc:
        return None, None, "hipcc not found"
    # Pin ONE offload arch: on a multi-GPU box hipcc defaults to every
    # visible arch, and the link then fails for targets whose device
    # libraries are not shipped (gfx1036 on stock ROCm) - learned the
    # hard way on the first doctor run, Dec 11, 2026.
    arch = f"--offload-arch={primary}"
    td = tempfile.mkdtemp(prefix="rocm-doctor-")
    src, exe = os.path.join(td, "smoke.cpp"), os.path.join(td, "smoke")
    open(src, "w").write(SMOKE_SRC)
    rc, out = run(f"{hipcc} -O2 {arch} -o {exe} {src} -I{rocm}/include -L{rocm}/lib -lrocblas -lhipblaslt -lhiprtc -lamdhip64", timeout=600)
    if rc != 0:
        return None, None, "smoke build failed: " + (out.strip().splitlines() or ["?"])[-1][:160]
    src2, exe2 = os.path.join(td, "smoke2.cpp"), os.path.join(td, "smoke2")
    open(src2, "w").write(SMOKE2_SRC)
    rc2, out2 = run(f"{hipcc} -O2 {arch} -o {exe2} {src2} -I{rocm}/include -L{rocm}/lib -lrocsparse -lMIOpen -lrccl -lamdhip64", timeout=600)
    if rc2 != 0:
        exe2 = None  # phase-2 libraries unavailable - reported UNKNOWN, not FAIL
    return exe, exe2, None


def section_smokes(exe, exe2, primary_target, adapters=None):
    out = {}
    for mode, arg in (("hip", primary_target), ("blas", None), ("lt", None)):
        run_it, why = smoke_dispatch(mode, adapters)
        if not run_it:
            out[mode] = {"status": UNKNOWN, "evidence": why[:160]}
            continue
        rc, txt = run(f"{exe} {mode} {arg or ''}", timeout=300)
        line = (txt.strip().splitlines() or ["no output"])[0]
        out[mode] = {"status": PASS if rc == 0 else FAIL, "evidence": line[:160]}
    for mode in ("sparse", "miopen", "rccl"):
        run_it, why = smoke_dispatch(mode, adapters)
        if not run_it:
            out[mode] = {"status": UNKNOWN, "evidence": why[:160]}
            continue
        if exe2 is None:
            out[mode] = {"status": UNKNOWN, "evidence": "phase-2 smoke binary did not build (library or headers unavailable)"}
            continue
        rc, txt = run(f"{exe2} {mode}", timeout=300)
        line = (txt.strip().splitlines() or ["no output"])[0]
        out[mode] = {"status": PASS if rc == 0 else FAIL, "evidence": line[:160]}
    return out


def section_clocks(exe, gpu_index=0):
    samples = {"sclk": [], "power": [], "temp": []}
    stop = threading.Event()

    def sampler():
        while not stop.is_set():
            rc, out = run(f"rocm-smi -d {gpu_index} --showclocks --showpower --showtemp 2>/dev/null", timeout=20)
            m = re.search(r"sclk clock level: \S+ \((\d+)Mhz\)", out)
            if m: samples["sclk"].append(int(m.group(1)))
            m = re.search(r"Average Graphics Package Power \(W\): ([0-9.]+)", out)
            if m: samples["power"].append(float(m.group(1)))
            m = re.search(r"Temperature \(Sensor edge\) \(C\): ([0-9.]+)", out)
            if m: samples["temp"].append(float(m.group(1)))
            time.sleep(1)

    th = threading.Thread(target=sampler, daemon=True); th.start()
    rc, txt = run(f"{exe} burn 45", timeout=180)
    stop.set(); th.join(timeout=25)
    s = sorted(samples["sclk"])
    if rc != 0:
        return {"status": FAIL, "evidence": (txt.strip().splitlines() or ["burn failed"])[0][:140]}
    if len(s) < 8:
        return {"status": UNKNOWN, "evidence": f"only {len(s)} clock samples captured - cannot judge sustained clocks"}
    median, mx = s[len(s) // 2], s[-1]
    p = sorted(samples["power"]); t = sorted(samples["temp"])
    holds = median >= 0.9 * mx
    return {"status": PASS if holds else FAIL,
            "evidence": f"sustained load 45 s: SCLK median {median} MHz, max {mx} MHz ({'holds boost' if holds else 'median below 90% of max - clock state suspect'}); "
                        f"power median {p[len(p)//2] if p else '?'} W; temp max {t[-1] if t else '?'} C; {len(s)} samples"}


def main():
    ap = argparse.ArgumentParser(description="ROCm doctor - live health check for consumer AMD cards")
    ap.add_argument("--rocm-path", default="/opt/rocm")
    ap.add_argument("--tree", default=None)
    ap.add_argument("--checker", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "gfx_target_check2.py"))
    ap.add_argument("--gpu", type=int, default=0, help="rocm-smi device index for the clock validator")
    ap.add_argument("--skip-clocks", action="store_true")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--bundle", metavar="PATH.zip")
    ap.add_argument("--answers", default=None,
                    help="path to a library_answers.json (default: standard lookup, see answers.py)")
    a = ap.parse_args()
    if a.answers and _answers_mod is not None:
        global _ANSWERS
        _ANSWERS = _answers_mod.load_answers(a.answers)

    user = os.environ.get("USER", "unknown")
    report = {"tool": "rocm-doctor 1.0", "rocm_path": a.rocm_path}
    report["system"] = section_system()
    report["devices"] = section_devices()
    report["permissions"] = section_permissions(user)
    targets = [ag["target"] for ag in report["devices"].get("agents", [])]
    report["targets"] = section_targets(a.checker, a.rocm_path, a.tree, targets, a.answers) if targets else {"status": UNKNOWN, "evidence": "no agents to check"}
    primary = "gfx1201" if "gfx1201" in targets else (targets[0] if targets else "gfx1201")
    report["adapters"] = section_adapters(a.rocm_path)
    report["gotchas"] = section_gotchas({"targets": set(targets), "env": dict(os.environ),
                                         "rocm_version": read_rocm_version(a.rocm_path)})
    exe, exe2, err = build_smoke(a.rocm_path, primary)
    if exe is None:
        report["smokes"] = {"status": FAIL, "evidence": err}
        report["clocks"] = {"status": UNKNOWN, "evidence": "smoke binary unavailable"}
    else:
        report["smokes"] = section_smokes(exe, exe2, primary, adapters=report["adapters"])
        report["clocks"] = {"status": UNKNOWN, "evidence": "skipped by flag"} if a.skip_clocks else section_clocks(exe, a.gpu)

    def any_fail(x):
        if isinstance(x, dict):
            if x.get("status") == FAIL:
                return True
            return any(any_fail(v) for v in x.values())
        return False

    report["verdict"] = "issues found" if any_fail(report) else "no failures"
    if a.bundle:
        with zipfile.ZipFile(a.bundle, "w") as z:
            z.writestr("doctor.json", json.dumps(report, indent=1))
            for name, cmd in (("rocminfo.txt", "rocminfo"), ("rocm-smi.txt", "rocm-smi"),
                              ("uname.txt", "uname -a"), ("firmware.txt", "ls /lib/firmware/amdgpu")):
                rc, out = run(cmd, timeout=60)
                z.writestr(name, out)
    if a.json:
        print(json.dumps(report, indent=1))
    else:
        print("ROCm DOCTOR")
        for sec in ("system", "devices", "permissions", "targets"):
            s = report[sec]
            print(f"  {sec:<12} {s['status'].upper():<7} {s.get('evidence', '')}")
        if isinstance(report.get("gotchas"), dict):
            g = report["gotchas"]
            print(f"  {'gotchas':<12} {g['status'].upper():<7} {g.get('evidence', '')}")
            for r in g.get("rules", []):
                print(f"  gotcha-{r['id']:<28} {r['status'].upper():<7} {r.get('evidence', '')[:140]}")
        if isinstance(report.get("adapters"), dict):
            for lib, s in report["adapters"].items():
                print(f"  adapter-{lib:<9} {s['status'].upper():<7} {s.get('handler') or '-'}: {s.get('evidence', '')}")
        if "smokes" in report and isinstance(report["smokes"], dict) and "evidence" not in report["smokes"]:
            for mode, s in report["smokes"].items():
                print(f"  smoke-{mode:<7} {s['status'].upper():<7} {s['evidence']}")
        elif "smokes" in report:
            print(f"  smokes       {report['smokes']['status'].upper():<7} {report['smokes'].get('evidence', '')}")
        print(f"  clocks       {report['clocks']['status'].upper():<7} {report['clocks'].get('evidence', '')}")
        print(f"VERDICT: {report['verdict']}")
    return 1 if report["verdict"] == "issues found" else 0


if __name__ == "__main__":
    sys.exit(main())
