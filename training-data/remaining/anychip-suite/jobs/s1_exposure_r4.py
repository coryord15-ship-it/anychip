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

prev = json.load(open(os.path.join(OUT, "s1_exposure_r3.json")))
res["fp8_sig_errors"] = prev.get("fp8_sig_errors")
print("SIG ERRORS:", json.dumps(prev.get("fp8_sig_errors"), indent=1)[:900], flush=True)

beat("find llvm tools")
rc, out = sh("ls /opt/rocm/lib/llvm/bin/ 2>/dev/null | grep -E 'objdump|bundler' ; "
             "find /opt/rocm* -name 'llvm-objdump' 2>/dev/null | head -3; "
             "find /opt/rocm* -name 'clang-offload-bundler' 2>/dev/null | head -3")
res["llvm_tools"] = out.strip()
print(out, flush=True)

beat("rocwmma fp8 call site")
rc, out = sh("grep -rn 'fp8_fp8' /opt/rocm/include/rocwmma/ 2>/dev/null | head -8; "
             "grep -rn 'wmma_f32_16x16x16_fp8' /opt/rocm/include/rocwmma/ 2>/dev/null | head -8")
res["rocwmma_fp8_callsite"] = out.strip()[:1500]
print(out[:1200], flush=True)

with open(os.path.join(OUT, "s1_exposure_r4.json"), "w") as f:
    json.dump(res, f, indent=1)
beat("round 4 recon complete")
