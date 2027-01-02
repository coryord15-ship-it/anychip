import json, os, re, subprocess, time

OUT = os.path.expanduser("~/battery-out")
WORK = os.path.expanduser("~/battery-out/exposure")
os.makedirs(WORK, exist_ok=True)
res = {}

def beat(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)

def sh(cmd, timeout=300, cwd=WORK):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True,
                       timeout=timeout, cwd=cwd)
    return r.returncode, (r.stdout + r.stderr)

# ---- Tier 1 redo: read the preprocessed FILE, with controls ----------------
beat("tier1 redo: reading .ii file with controls")
src = []
names = []
prev = json.load(open(os.path.join(OUT, "s1_exposure.json")))
CANDS = list(prev["has_builtin_device_pass"].keys())
names = CANDS + ["__builtin_amdgcn_definitely_not_real_123"]
for i, name in enumerate(names):
    src.append(f"#if __has_builtin({name})\nTOKEN_YES_{i}\n#else\nTOKEN_NO_{i}\n#endif")
with open(os.path.join(WORK, "hb2.cpp"), "w") as f:
    f.write("\n".join(src) + "\n")
rc, out = sh("/opt/rocm/bin/hipcc -x hip --offload-arch=gfx1201 --cuda-device-only -E hb2.cpp -o hb2.ii")
text = ""
try:
    text = open(os.path.join(WORK, "hb2.ii")).read()
except Exception as e:
    res["tier1_file_error"] = str(e)
hasb = {}
for i, name in enumerate(names):
    hasb[name] = f"TOKEN_YES_{i}" in text
res["control_nonsense_present"] = hasb.pop("__builtin_amdgcn_definitely_not_real_123")
res["control_iu4_present"] = hasb.get("__builtin_amdgcn_wmma_i32_16x16x32_iu4_w32_gfx12")
res["has_builtin_device_pass"] = hasb
beat(f"tier1 redo: {sum(hasb.values())}/{len(hasb)} present; control iu4={res['control_iu4_present']} nonsense={res['control_nonsense_present']}")

# ---- rocWMMA header grep for fp8 wmma call sites ---------------------------
beat("rocwmma header grep")
rc, out = sh("grep -rn 'wmma_f32_16x16x32' /opt/rocm/include/rocwmma/ 2>/dev/null | head -20; "
             "grep -rn 'fp8' /opt/rocm/include/rocwmma/internal/*.hpp 2>/dev/null | grep -i wmma | head -10")
res["rocwmma_grep"] = out[:2500]

# ---- Tier 2 redo: full errors + real disassembly ---------------------------
beat("tier2 redo: errors and disassembly")
diag = {}
for name in ("wmma_fp8_fp8", "wmma_fp8_bf8", "sdot4", "sdot8", "fdot2"):
    rc, out = sh(f"/opt/rocm/bin/hipcc -O2 --offload-arch=gfx1201 -c call_{name}.cpp -o /dev/null")
    diag[f"{name}_error"] = out.strip()[:800]
for name in ("wmma_f16", "wmma_bf16", "udot4", "cvt_pk_fp8", "cvt_pk_bf8", "cvt_sr_fp8"):
    rc, out = sh(f"/opt/rocm/bin/llvm-objdump -d call_{name}.o 2>&1 | head -30")
    diag[f"{name}_objdump_head"] = out[:900]
    rc, out = sh(f"/opt/rocm/bin/llvm-objdump -d call_{name}.o 2>/dev/null | grep -oE 'v_[a-z0-9_]+' | sort -u | head -20")
    diag[f"{name}_vinstr"] = out.strip().split("\n") if out.strip() else []
res["tier2_diag"] = diag
beat("tier2 redo done")

with open(os.path.join(OUT, "s1_exposure_fix.json"), "w") as f:
    json.dump(res, f, indent=1)
print(json.dumps({"present": [k for k, v in hasb.items() if v],
                  "control_iu4": res["control_iu4_present"],
                  "control_nonsense": res["control_nonsense_present"],
                  "rocwmma_grep": res["rocwmma_grep"][:600],
                  "fp8_error": diag.get("wmma_fp8_fp8_error", "")[:400],
                  "f16_vinstr": diag.get("wmma_f16_vinstr"),
                  "udot4_vinstr": diag.get("udot4_vinstr"),
                  "cvt_pk_fp8_vinstr": diag.get("cvt_pk_fp8_vinstr")}, indent=1), flush=True)
beat("exposure fix complete")
