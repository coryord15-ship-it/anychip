#!/usr/bin/env python3
"""Battery session 3 - C7: feature-chain fix + GUARDED retest of the
iGPU Vulkan lane, then (only if the lane lands and the box is
healthy) the C7 items #1876/#1939 (timing curve on the fixed host)
and #1875 (FP8-via-FP16 accuracy vs native FP8 on the 9070).
If the Vulkan lane faults again: wall recorded, no blind retry -
the build's second vehicle (raw-HIP single-device) gets one
guarded attempt instead. Health checks bracket every risky step."""
import base64, json, os, re, shutil, subprocess, sys, time
_VENV = os.path.expanduser("~/torch211-venv/bin/python")
if "torch211-venv" not in sys.executable and os.path.exists(_VENV):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)] + sys.argv[1:])
import numpy as np

OUT = os.path.expanduser("~/battery-out")
WORK = os.path.join(OUT, "s3", "c7work")
ZB = os.path.expanduser("~/fp8-2000-run-zb/c7_igpu")
os.makedirs(WORK, exist_ok=True)
sys.path.insert(0, os.path.join(OUT, "s3", "refs"))
res = {"boundary": {"device": "iGPU gfx1036 (AMD Radeon Graphics, "
                    "RADV RAPHAEL_MENDOCINO) via Vulkan; native-FP8 "
                    "comparison arm on RX 9070 XT gfx1201",
                    "stack": "RADV, glslangValidator 15.1.0, ROCm 7.2.4",
                    "date": time.strftime("%Y-%m-%d %H:%M %Z")}}
def beat(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)
def sh(cmd, timeout=120, cwd=WORK, env=None):
    e = dict(os.environ)
    if env: e.update(env)
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True,
                           timeout=timeout, cwd=cwd, env=e)
        return r.returncode, r.stdout + r.stderr
    except subprocess.TimeoutExpired:
        return -9, "TIMEOUT"

def health(tag):
    h = {}
    rc, out = sh("vulkaninfo --summary 2>/dev/null | grep -c deviceName", timeout=60, cwd="/tmp")
    h['vulkan_devices'] = out.strip()
    rc, out = sh("rocm-smi --showuse 2>&1 | grep -c 'GPU use'", timeout=60, cwd="/tmp")
    h['rocm_smi_gpus'] = out.strip()
    try:
        import torch
        a = torch.randn(256, 256, device='cuda')
        b = (a @ a).sum().item()
        h['torch_9070_gemm'] = 'ok' if np.isfinite(b) else 'nonfinite'
    except Exception as ex:
        h['torch_9070_gemm'] = f'ERR {str(ex)[:120]}'
    res.setdefault('health', {})[tag] = h
    beat(f"health[{tag}]: {h}")
    return h.get('torch_9070_gemm') == 'ok'

def _run_dist(dname, gen, S, torch, beat):
    import s3quant
    A = gen(S * S).reshape(S, S).astype(np.float64)
    B = gen(S * S).reshape(S, S).astype(np.float64)
    def q8(X):
        s = np.max(np.abs(X)) / 448.0
        codes, deq, _ = s3quant.encode_vec('E4M3FN', X / s)
        return codes, deq * s, s
    ca, da, sa = q8(A)
    cb, db, sb = q8(B)
    da.astype(np.float16).tofile(os.path.join(WORK, 'a16.bin'))
    db.astype(np.float16).tofile(os.path.join(WORK, 'b16.bin'))
    rc, out = sh(f"./igpu_host_fixed -1 {S}", timeout=300,
                 env={'C7_AFILE': 'a16.bin', 'C7_BFILE': 'b16.bin',
                      'C7_CFILE': 'c_igpu.bin'})
    cig = np.fromfile(os.path.join(WORK, 'c_igpu.bin'), dtype=np.float32).reshape(S, S)
    qa = torch.tensor(ca, dtype=torch.int64, device='cuda').to(torch.uint8).view(torch.float8_e4m3fn)
    qb = torch.tensor(cb, dtype=torch.int64, device='cuda').to(torch.uint8).view(torch.float8_e4m3fn)
    cnat = torch._scaled_mm(qa, qb.t().contiguous().t(),
                            scale_a=torch.tensor(float(sa), device='cuda'),
                            scale_b=torch.tensor(float(sb), device='cuda'),
                            out_dtype=torch.float32).cpu().numpy()
    ref = (da @ db)
    def rl2(x):
        return float(np.sqrt(np.sum((x - ref) ** 2) / np.sum(ref ** 2)))
    out_rec = {'igpu_rel_l2': rl2(cig), 'native_rel_l2': rl2(cnat),
               'host_out_tail': out[-200:]}
    beat(f"  #1875 {dname}: igpu {out_rec['igpu_rel_l2']:.3e} "
         f"native {out_rec['native_rel_l2']:.3e}")
    return out_rec

beat("setup")
for f in ('igpu_fp16_gemm.comp', 'raw_hip_igpu.cu', 'build_hip.sh'):
    shutil.copy(os.path.join(ZB, f), os.path.join(WORK, f))
with open(os.path.join(WORK, 'igpu_host_fixed.c'), 'wb') as f:
    f.write(base64.b64decode("LyogQzcgLSBpR1BVIHZlaGljbGUgaG9zdCwgRkVBVFVSRS1DSEFJTiBGSVhFRCAoYmF0dGVyeSBzZXNzaW9uIDMpLgogKiBXaGF0IHdhcyB3cm9uZyBpbiB0aGUgemVyby1ibG9ja2VkIGJ1aWxkJ3MgaG9zdCAodGhlIGZhdWx0aW5nIG9uZSk6CiAqICAgLSBWa0FwcGxpY2F0aW9uSW5mby5hcGlWZXJzaW9uIHdhcyBWS19BUElfVkVSU0lPTl8xXzEgd2hpbGUgdGhlCiAqICAgICBkZXZpY2Ugd2FzIGNyZWF0ZWQgd2l0aCBhIHBOZXh0IGNoYWluIG9mIDEuMi1lcmEgZmVhdHVyZQogKiAgICAgc3RydWN0cyAoMTYtYml0IHN0b3JhZ2UgKyBzaGFkZXIgZmxvYXQxNikgYW5kIE5PIGRldmljZQogKiAgICAgZXh0ZW5zaW9ucyBlbmFibGVkLiBVbmRlciBhIDEuMSBpbnN0YW5jZSB0aG9zZSBmZWF0dXJlcyBhcmUKICogICAgIGV4dGVuc2lvbiBmZWF0dXJlczsgd2l0aCB0aGUgZXh0ZW5zaW9ucyBuZXZlciBlbmFibGVkLCB0aGUKICogICAgIGNoYWluIGNvdWxkIGJlIHNpbGVudGx5IGlnbm9yZWQsIGxlYXZpbmcgdGhlIGZlYXR1cmVzIE9GRgogKiAgICAgd2hpbGUgdGhlIFNQSVItViBkZWNsYXJlcyBGbG9hdDE2IC8gMTYtYml0LXN0b3JhZ2UKICogICAgIGNhcGFiaWxpdGllcyAtIGEgcGlwZWxpbmUgdGhlIGRyaXZlciBhY2NlcHRzIGFuZCB0aGUgR1BVCiAqICAgICBmYXVsdHMgb24gYXQgZGlzcGF0Y2ggKEdQVVZNIHByb3RlY3Rpb24gZmF1bHQsIGNvbnRleHQgbG9zdCwKICogICAgIEphbiAxIHNtb2tlKS4KICogVGhlIGZpeCwgbGluayBieSBsaW5rOgogKiAgIC0gYXBpVmVyc2lvbiA9IFZLX0FQSV9WRVJTSU9OXzFfMyAodGhlIGZlYXR1cmVzIGFyZSBjb3JlKS4KICogICAtIEZlYXR1cmVzIGFyZSBRVUVSSUVEIGZpcnN0ICh2a0dldFBoeXNpY2FsRGV2aWNlRmVhdHVyZXMyIHdpdGgKICogICAgIHRoZSBzYW1lIGNoYWluKTsgdGhlIGNyZWF0ZSBjaGFpbiBpcyBidWlsdCBmcm9tIHRoZSBxdWVyaWVkCiAqICAgICB2YWx1ZXMgb25seS4gSWYgZWl0aGVyIGZlYXR1cmUgaXMgdW5zdXBwb3J0ZWQgdGhlIGhvc3QgZXhpdHMKICogICAgIHdpdGggYSBuYW1lZCBtZXNzYWdlIEJFRk9SRSBhbnkgZGV2aWNlIGlzIGNyZWF0ZWQgLSBhIHdhbGwKICogICAgIHJlc3VsdCwgbmV2ZXIgYSBmYXVsdC4KICogICAtIFRoZSBkZXZpY2UgaXMgc2VsZWN0ZWQgQlkgTkFNRSAoaW50ZWdyYXRlZCAnUmFkZW9uCiAqICAgICBHcmFwaGljcycpLCBuZXZlciBieSBhIGJhcmUgaW5kZXg7IGFyZ3ZbMV0gbWF5IG92ZXJyaWRlIHdpdGgKICogICAgIGFuIGV4cGxpY2l0IGluZGV4LgogKiAgIC0gQzdfR1VBUkQ9MSBzdG9wcyBhZnRlciB0aGUgc2luZ2xlIHNlbGYtY2hlY2sgZGlzcGF0Y2ggKHRoZQogKiAgICAgZ3VhcmRlZCByZXRlc3QpOyB0aGUgdGltaW5nIGxvb3AgcnVucyBvbmx5IHVuZ3VhcmRlZC4KICogRXZlcnl0aGluZyBlbHNlIChidWZmZXJzLCBzaGFkZXIsIHNlbGYtY2hlY2sgbWF0aCkgaXMgdGhlCiAqIG9yaWdpbmFsIGJ1aWxkJ3MsIHVuY2hhbmdlZC4KICogVXNhZ2U6IC4vaWdwdV9ob3N0X2ZpeGVkIFtkZXZpY2VfaW5kZXh8LTFdIFtzaXplXQogKiAgICAgICAgKC0xID0gc2VsZWN0IGJ5IG5hbWUsIHRoZSBkZWZhdWx0KQogKi8KI2luY2x1ZGUgPHN0ZGlvLmg+CiNpbmNsdWRlIDxzdGRsaWIuaD4KI2luY2x1ZGUgPHN0cmluZy5oPgojaW5jbHVkZSA8bWF0aC5oPgojaW5jbHVkZSA8dGltZS5oPgojaW5jbHVkZSA8dnVsa2FuL3Z1bGthbi5oPgojZGVmaW5lIENLKHgpIGRvIHsgVmtSZXN1bHQgciA9ICh4KTsgaWYgKHIgIT0gVktfU1VDQ0VTUykgeyBcCiAgICBmcHJpbnRmKHN0ZGVyciwgIlZLIGZhaWwgJWQgbGluZSAlZFxuIiwgciwgX19MSU5FX18pOyBleGl0KDEpOyB9IH0gd2hpbGUgKDApCgp0eXBlZGVmIHN0cnVjdCB7IFZrRGV2aWNlIGRldjsgVmtQaHlzaWNhbERldmljZSBwaHlzOyBWa1F1ZXVlIHE7IHVpbnQzMl90IHFmYW07IFZrQ29tbWFuZFBvb2wgcG9vbDsgfSBDdHg7CnR5cGVkZWYgc3RydWN0IHsgVmtCdWZmZXIgYnVmOyBWa0RldmljZU1lbW9yeSBtZW07IHZvaWQgKnB0cjsgVmtEZXZpY2VTaXplIHNpemU7IH0gQnVmOwpzdGF0aWMgdWludDMyX3QgZmluZF9tZW0oVmtQaHlzaWNhbERldmljZSBwLCB1aW50MzJfdCB0YiwgVmtNZW1vcnlQcm9wZXJ0eUZsYWdzIHcpIHsKICAgIFZrUGh5c2ljYWxEZXZpY2VNZW1vcnlQcm9wZXJ0aWVzIG1wOyB2a0dldFBoeXNpY2FsRGV2aWNlTWVtb3J5UHJvcGVydGllcyhwLCAmbXApOwogICAgZm9yICh1aW50MzJfdCBpID0gMDsgaSA8IG1wLm1lbW9yeVR5cGVDb3VudDsgaSsrKQogICAgICAgIGlmICgodGIgJiAoMXUgPDwgaSkpICYmIChtcC5tZW1vcnlUeXBlc1tpXS5wcm9wZXJ0eUZsYWdzICYgdykgPT0gdykgcmV0dXJuIGk7CiAgICBleGl0KDEpOwp9CnN0YXRpYyBCdWYgbWtidWYoQ3R4ICpjLCBWa0RldmljZVNpemUgc3opIHsKICAgIEJ1ZiBiOyBiLnNpemUgPSBzejsKICAgIFZrQnVmZmVyQ3JlYXRlSW5mbyBiaSA9IHsgLnNUeXBlID0gVktfU1RSVUNUVVJFX1RZUEVfQlVGRkVSX0NSRUFURV9JTkZPLCAuc2l6ZSA9IHN6LAogICAgICAgIC51c2FnZSA9IFZLX0JVRkZFUl9VU0FHRV9TVE9SQUdFX0JVRkZFUl9CSVQsIC5zaGFyaW5nTW9kZSA9IFZLX1NIQVJJTkdfTU9ERV9FWENMVVNJVkUgfTsKICAgIENLKHZrQ3JlYXRlQnVmZmVyKGMtPmRldiwgJmJpLCBOVUxMLCAmYi5idWYpKTsKICAgIFZrTWVtb3J5UmVxdWlyZW1lbnRzIG1yOyB2a0dldEJ1ZmZlck1lbW9yeVJlcXVpcmVtZW50cyhjLT5kZXYsIGIuYnVmLCAmbXIpOwogICAgVmtNZW1vcnlBbGxvY2F0ZUluZm8gYWkgPSB7IC5zVHlwZSA9IFZLX1NUUlVDVFVSRV9UWVBFX01FTU9SWV9BTExPQ0FURV9JTkZPLCAuYWxsb2NhdGlvblNpemUgPSBtci5zaXplLAogICAgICAgIC5tZW1vcnlUeXBlSW5kZXggPSBmaW5kX21lbShjLT5waHlzLCBtci5tZW1vcnlUeXBlQml0cywKICAgICAgICAgICAgVktfTUVNT1JZX1BST1BFUlRZX0hPU1RfVklTSUJMRV9CSVQgfCBWS19NRU1PUllfUFJPUEVSVFlfSE9TVF9DT0hFUkVOVF9CSVQpIH07CiAgICBDSyh2a0FsbG9jYXRlTWVtb3J5KGMtPmRldiwgJmFpLCBOVUxMLCAmYi5tZW0pKTsKICAgIENLKHZrQmluZEJ1ZmZlck1lbW9yeShjLT5kZXYsIGIuYnVmLCBiLm1lbSwgMCkpOwogICAgQ0sodmtNYXBNZW1vcnkoYy0+ZGV2LCBiLm1lbSwgMCwgc3osIDAsICZiLnB0cikpOwogICAgcmV0dXJuIGI7Cn0Kc3RhdGljIGRvdWJsZSBub3dfcyh2b2lkKSB7IHN0cnVjdCB0aW1lc3BlYyB0czsgY2xvY2tfZ2V0dGltZShDTE9DS19NT05PVE9OSUMsICZ0cyk7CiAgICByZXR1cm4gdHMudHZfc2VjICsgdHMudHZfbnNlYyAqIDFlLTk7IH0KCmludCBtYWluKGludCBhcmdjLCBjaGFyICoqYXJndikgewogICAgaW50IHdhbnQgPSBhcmdjID4gMSA/IGF0b2koYXJndlsxXSkgOiAtMTsKICAgIGludCBTID0gYXJnYyA+IDIgPyBhdG9pKGFyZ3ZbMl0pIDogMjU2OwogICAgaW50IGd1YXJkID0gZ2V0ZW52KCJDN19HVUFSRCIpICE9IE5VTEw7CiAgICBWa0FwcGxpY2F0aW9uSW5mbyBhcHAgPSB7IC5zVHlwZSA9IFZLX1NUUlVDVFVSRV9UWVBFX0FQUExJQ0FUSU9OX0lORk8sIC5hcGlWZXJzaW9uID0gVktfQVBJX1ZFUlNJT05fMV8zIH07CiAgICBWa0luc3RhbmNlQ3JlYXRlSW5mbyBpY2kgPSB7IC5zVHlwZSA9IFZLX1NUUlVDVFVSRV9UWVBFX0lOU1RBTkNFX0NSRUFURV9JTkZPLCAucEFwcGxpY2F0aW9uSW5mbyA9ICZhcHAgfTsKICAgIFZrSW5zdGFuY2UgaW5zdDsgQ0sodmtDcmVhdGVJbnN0YW5jZSgmaWNpLCBOVUxMLCAmaW5zdCkpOwogICAgdWludDMyX3QgbmQgPSAwOyBDSyh2a0VudW1lcmF0ZVBoeXNpY2FsRGV2aWNlcyhpbnN0LCAmbmQsIE5VTEwpKTsKICAgIFZrUGh5c2ljYWxEZXZpY2UgKmRzID0gY2FsbG9jKG5kLCBzaXplb2YgKmRzKTsgQ0sodmtFbnVtZXJhdGVQaHlzaWNhbERldmljZXMoaW5zdCwgJm5kLCBkcykpOwogICAgaW50IHNlbCA9IC0xOwogICAgZm9yICh1aW50MzJfdCBpID0gMDsgaSA8IG5kOyBpKyspIHsKICAgICAgICBWa1BoeXNpY2FsRGV2aWNlUHJvcGVydGllcyBwcjsgdmtHZXRQaHlzaWNhbERldmljZVByb3BlcnRpZXMoZHNbaV0sICZwcik7CiAgICAgICAgcHJpbnRmKCIgIFsldV0gJXMgKHR5cGUgJWQpXG4iLCBpLCBwci5kZXZpY2VOYW1lLCBwci5kZXZpY2VUeXBlKTsKICAgICAgICBpZiAod2FudCA+PSAwICYmIChpbnQpaSA9PSB3YW50KSBzZWwgPSAoaW50KWk7CiAgICAgICAgaWYgKHdhbnQgPCAwICYmIHNlbCA8IDAgJiYgcHIuZGV2aWNlVHlwZSA9PSBWS19QSFlTSUNBTF9ERVZJQ0VfVFlQRV9JTlRFR1JBVEVEX0dQVQogICAgICAgICAgICAmJiBzdHJzdHIocHIuZGV2aWNlTmFtZSwgIkdyYXBoaWNzIikpIHNlbCA9IChpbnQpaTsKICAgIH0KICAgIGlmIChzZWwgPCAwKSB7IGZwcmludGYoc3RkZXJyLCAibm8gZGV2aWNlIHNlbGVjdGVkXG4iKTsgcmV0dXJuIDM7IH0KICAgIFZrUGh5c2ljYWxEZXZpY2VQcm9wZXJ0aWVzIHByOyB2a0dldFBoeXNpY2FsRGV2aWNlUHJvcGVydGllcyhkc1tzZWxdLCAmcHIpOwogICAgcHJpbnRmKCJTRUxFQ1RFRCBbJWRdICVzXG4iLCBzZWwsIHByLmRldmljZU5hbWUpOwogICAgQ3R4IGMgPSB7IDAgfTsgYy5waHlzID0gZHNbc2VsXTsKICAgIC8qIC0tLSB0aGUgZml4OiBxdWVyeSBmaXJzdCwgZW5hYmxlIG9ubHkgd2hhdCB0aGUgZGV2aWNlIHJlcG9ydHMgLS0tICovCiAgICBWa1BoeXNpY2FsRGV2aWNlMTZCaXRTdG9yYWdlRmVhdHVyZXMgcTE2ID0gewogICAgICAgIC5zVHlwZSA9IFZLX1NUUlVDVFVSRV9UWVBFX1BIWVNJQ0FMX0RFVklDRV8xNkJJVF9TVE9SQUdFX0ZFQVRVUkVTIH07CiAgICBWa1BoeXNpY2FsRGV2aWNlU2hhZGVyRmxvYXQxNkludDhGZWF0dXJlcyBxZjE2ID0gewogICAgICAgIC5zVHlwZSA9IFZLX1NUUlVDVFVSRV9UWVBFX1BIWVNJQ0FMX0RFVklDRV9TSEFERVJfRkxPQVQxNl9JTlQ4X0ZFQVRVUkVTLAogICAgICAgIC5wTmV4dCA9ICZxMTYgfTsKICAgIFZrUGh5c2ljYWxEZXZpY2VGZWF0dXJlczIgcWYyID0geyAuc1R5cGUgPSBWS19TVFJVQ1RVUkVfVFlQRV9QSFlTSUNBTF9ERVZJQ0VfRkVBVFVSRVNfMiwKICAgICAgICAucE5leHQgPSAmcWYxNiB9OwogICAgdmtHZXRQaHlzaWNhbERldmljZUZlYXR1cmVzMihjLnBoeXMsICZxZjIpOwogICAgcHJpbnRmKCJGRUFUVVJFUyBxdWVyaWVkOiBzaGFkZXJGbG9hdDE2PSVkIHN0b3JhZ2VCdWZmZXIxNkJpdEFjY2Vzcz0lZFxuIiwKICAgICAgICAgICBxZjE2LnNoYWRlckZsb2F0MTYsIHExNi5zdG9yYWdlQnVmZmVyMTZCaXRBY2Nlc3MpOwogICAgaWYgKCFxZjE2LnNoYWRlckZsb2F0MTYgfHwgIXExNi5zdG9yYWdlQnVmZmVyMTZCaXRBY2Nlc3MpIHsKICAgICAgICBmcHJpbnRmKHN0ZGVyciwgIldBTEw6IGRldmljZSBkb2VzIG5vdCByZXBvcnQgdGhlIGZsb2F0MTYvMTYtYml0LXN0b3JhZ2UgIgogICAgICAgICAgICAgICAgICAgICAgICAiZmVhdHVyZXMgdGhpcyBsYW5lIG5lZWRzOyBubyBkZXZpY2UgY3JlYXRlZC5cbiIpOwogICAgICAgIHJldHVybiA0OwogICAgfQogICAgdWludDMyX3QgbnEgPSAwOyB2a0dldFBoeXNpY2FsRGV2aWNlUXVldWVGYW1pbHlQcm9wZXJ0aWVzKGMucGh5cywgJm5xLCBOVUxMKTsKICAgIFZrUXVldWVGYW1pbHlQcm9wZXJ0aWVzICpxZiA9IGNhbGxvYyhucSwgc2l6ZW9mICpxZik7CiAgICB2a0dldFBoeXNpY2FsRGV2aWNlUXVldWVGYW1pbHlQcm9wZXJ0aWVzKGMucGh5cywgJm5xLCBxZik7CiAgICBmb3IgKHVpbnQzMl90IGkgPSAwOyBpIDwgbnE7IGkrKykgaWYgKHFmW2ldLnF1ZXVlRmxhZ3MgJiBWS19RVUVVRV9DT01QVVRFX0JJVCkgeyBjLnFmYW0gPSBpOyBicmVhazsgfQogICAgZmxvYXQgcHJpbyA9IDEuMGY7CiAgICBWa0RldmljZVF1ZXVlQ3JlYXRlSW5mbyBxY2kgPSB7IC5zVHlwZSA9IFZLX1NUUlVDVFVSRV9UWVBFX0RFVklDRV9RVUVVRV9DUkVBVEVfSU5GTywKICAgICAgICAucXVldWVGYW1pbHlJbmRleCA9IGMucWZhbSwgLnF1ZXVlQ291bnQgPSAxLCAucFF1ZXVlUHJpb3JpdGllcyA9ICZwcmlvIH07CiAgICBWa1BoeXNpY2FsRGV2aWNlMTZCaXRTdG9yYWdlRmVhdHVyZXMgczE2ID0gewogICAgICAgIC5zVHlwZSA9IFZLX1NUUlVDVFVSRV9UWVBFX1BIWVNJQ0FMX0RFVklDRV8xNkJJVF9TVE9SQUdFX0ZFQVRVUkVTLAogICAgICAgIC5zdG9yYWdlQnVmZmVyMTZCaXRBY2Nlc3MgPSBxMTYuc3RvcmFnZUJ1ZmZlcjE2Qml0QWNjZXNzIH07CiAgICBWa1BoeXNpY2FsRGV2aWNlU2hhZGVyRmxvYXQxNkludDhGZWF0dXJlcyBzZjE2ID0gewogICAgICAgIC5zVHlwZSA9IFZLX1NUUlVDVFVSRV9UWVBFX1BIWVNJQ0FMX0RFVklDRV9TSEFERVJfRkxPQVQxNl9JTlQ4X0ZFQVRVUkVTLAogICAgICAgIC5zaGFkZXJGbG9hdDE2ID0gcWYxNi5zaGFkZXJGbG9hdDE2LCAucE5leHQgPSAmczE2IH07CiAgICBWa0RldmljZUNyZWF0ZUluZm8gZGNpID0geyAuc1R5cGUgPSBWS19TVFJVQ1RVUkVfVFlQRV9ERVZJQ0VfQ1JFQVRFX0lORk8sCiAgICAgICAgLnF1ZXVlQ3JlYXRlSW5mb0NvdW50ID0gMSwgLnBRdWV1ZUNyZWF0ZUluZm9zID0gJnFjaSwgLnBOZXh0ID0gJnNmMTYgfTsKICAgIENLKHZrQ3JlYXRlRGV2aWNlKGMucGh5cywgJmRjaSwgTlVMTCwgJmMuZGV2KSk7CiAgICBwcmludGYoIkRFVklDRSBDUkVBVEVEIHdpdGggcXVlcmllZCBmZWF0dXJlIGNoYWluXG4iKTsKICAgIHZrR2V0RGV2aWNlUXVldWUoYy5kZXYsIGMucWZhbSwgMCwgJmMucSk7CiAgICBWa0NvbW1hbmRQb29sQ3JlYXRlSW5mbyBjcGkgPSB7IC5zVHlwZSA9IFZLX1NUUlVDVFVSRV9UWVBFX0NPTU1BTkRfUE9PTF9DUkVBVEVfSU5GTywgLnF1ZXVlRmFtaWx5SW5kZXggPSBjLnFmYW0gfTsKICAgIENLKHZrQ3JlYXRlQ29tbWFuZFBvb2woYy5kZXYsICZjcGksIE5VTEwsICZjLnBvb2wpKTsKCiAgICBpbnQgTSA9IFMsIE4gPSBTLCBLID0gUzsKICAgIEJ1ZiBiYSA9IG1rYnVmKCZjLCAoVmtEZXZpY2VTaXplKU0gKiBLICogMik7CiAgICBCdWYgYmIgPSBta2J1ZigmYywgKFZrRGV2aWNlU2l6ZSlLICogTiAqIDIpOwogICAgQnVmIGJjID0gbWtidWYoJmMsIChWa0RldmljZVNpemUpTSAqIE4gKiA0KSwgYnAgPSBta2J1ZigmYywgMTIpOwogICAgdWludDE2X3QgKkEgPSBiYS5wdHIsICpCID0gYmIucHRyOwogICAgY29uc3QgY2hhciAqZGF0YV9hZiA9IGdldGVudigiQzdfQUZJTEUiKSwgKmRhdGFfYmYgPSBnZXRlbnYoIkM3X0JGSUxFIik7CiAgICBpbnQgZGF0YV9tb2RlID0gZGF0YV9hZiAmJiBkYXRhX2JmOwogICAgaWYgKGRhdGFfbW9kZSkgewogICAgICAgIEZJTEUgKmZhID0gZm9wZW4oZGF0YV9hZiwgInJiIiksICpmYiA9IGZvcGVuKGRhdGFfYmYsICJyYiIpOwogICAgICAgIGlmICghZmEgfHwgIWZiKSB7IGZwcmludGYoc3RkZXJyLCAiZGF0YSBmaWxlcyBtaXNzaW5nXG4iKTsgcmV0dXJuIDE7IH0KICAgICAgICBpZiAoZnJlYWQoQSwgMiwgKHNpemVfdClNICogSywgZmEpICE9IChzaXplX3QpTSAqIEspIHJldHVybiAxOwogICAgICAgIGlmIChmcmVhZChCLCAyLCAoc2l6ZV90KUsgKiBOLCBmYikgIT0gKHNpemVfdClLICogTikgcmV0dXJuIDE7CiAgICAgICAgZmNsb3NlKGZhKTsgZmNsb3NlKGZiKTsKICAgICAgICBwcmludGYoIkRBVEEgTU9ERTogb3BlcmFuZHMgbG9hZGVkIGZyb20gZmlsZXNcbiIpOwogICAgfQogICAgc3JhbmQoNyk7CiAgICBpZiAoIWRhdGFfbW9kZSkgewogICAgZm9yIChpbnQgaSA9IDA7IGkgPCBNICogSzsgaSsrKSB7IGZsb2F0IHYgPSBzaW5mKGkgKiAwLjAxZikgKiAwLjVmOwogICAgICAgIHVpbnQzMl90IHU7IGZsb2F0IGYgPSB2OyBtZW1jcHkoJnUsICZmLCA0KTsKICAgICAgICBpbnQgZSA9ICgodSA+PiAyMykgJiAweEZGKSAtIDExMjsgdWludDMyX3QgbSA9ICh1ID4+IDEzKSAmIDB4M0ZGOwogICAgICAgIEFbaV0gPSAodWludDE2X3QpKCgodSA+PiAxNikgJiAweDgwMDApIHwgKChlIDwgMCA/IDAgOiBlID4gMzEgPyAzMSA6IGUpIDw8IDEwKSB8IG0pOyB9CiAgICBmb3IgKGludCBpID0gMDsgaSA8IEsgKiBOOyBpKyspIHsgZmxvYXQgdiA9IGNvc2YoaSAqIDAuMDEzZikgKiAwLjVmOwogICAgICAgIHVpbnQzMl90IHU7IG1lbWNweSgmdSwgJnYsIDQpOwogICAgICAgIGludCBlID0gKCh1ID4+IDIzKSAmIDB4RkYpIC0gMTEyOyB1aW50MzJfdCBtID0gKHUgPj4gMTMpICYgMHgzRkY7CiAgICAgICAgQltpXSA9ICh1aW50MTZfdCkoKCh1ID4+IDE2KSAmIDB4ODAwMCkgfCAoKGUgPCAwID8gMCA6IGUgPiAzMSA/IDMxIDogZSkgPDwgMTApIHwgbSk7IH0KICAgIH0KICAgIHVpbnQzMl90ICpwcCA9IGJwLnB0cjsgcHBbMF0gPSBNOyBwcFsxXSA9IE47IHBwWzJdID0gSzsKICAgIFZrRGVzY3JpcHRvclNldExheW91dEJpbmRpbmcgYmluZHNbNF07CiAgICBmb3IgKGludCBpID0gMDsgaSA8IDQ7IGkrKykgeyBiaW5kc1tpXS5iaW5kaW5nID0gaTsgYmluZHNbaV0uZGVzY3JpcHRvclR5cGUgPSBWS19ERVNDUklQVE9SX1RZUEVfU1RPUkFHRV9CVUZGRVI7CiAgICAgICAgYmluZHNbaV0uZGVzY3JpcHRvckNvdW50ID0gMTsgYmluZHNbaV0uc3RhZ2VGbGFncyA9IFZLX1NIQURFUl9TVEFHRV9DT01QVVRFX0JJVDsgfQogICAgVmtEZXNjcmlwdG9yU2V0TGF5b3V0Q3JlYXRlSW5mbyBkbGkgPSB7IC5zVHlwZSA9IFZLX1NUUlVDVFVSRV9UWVBFX0RFU0NSSVBUT1JfU0VUX0xBWU9VVF9DUkVBVEVfSU5GTywKICAgICAgICAuYmluZGluZ0NvdW50ID0gNCwgLnBCaW5kaW5ncyA9IGJpbmRzIH07CiAgICBWa0Rlc2NyaXB0b3JTZXRMYXlvdXQgZHNsOyBDSyh2a0NyZWF0ZURlc2NyaXB0b3JTZXRMYXlvdXQoYy5kZXYsICZkbGksIE5VTEwsICZkc2wpKTsKICAgIFZrUGlwZWxpbmVMYXlvdXRDcmVhdGVJbmZvIHBsaSA9IHsgLnNUeXBlID0gVktfU1RSVUNUVVJFX1RZUEVfUElQRUxJTkVfTEFZT1VUX0NSRUFURV9JTkZPLAogICAgICAgIC5zZXRMYXlvdXRDb3VudCA9IDEsIC5wU2V0TGF5b3V0cyA9ICZkc2wgfTsKICAgIFZrUGlwZWxpbmVMYXlvdXQgbGF5OyBDSyh2a0NyZWF0ZVBpcGVsaW5lTGF5b3V0KGMuZGV2LCAmcGxpLCBOVUxMLCAmbGF5KSk7CiAgICBWa0Rlc2NyaXB0b3JQb29sU2l6ZSBwc3ogPSB7IC50eXBlID0gVktfREVTQ1JJUFRPUl9UWVBFX1NUT1JBR0VfQlVGRkVSLCAuZGVzY3JpcHRvckNvdW50ID0gNCB9OwogICAgVmtEZXNjcmlwdG9yUG9vbENyZWF0ZUluZm8gZHBpID0geyAuc1R5cGUgPSBWS19TVFJVQ1RVUkVfVFlQRV9ERVNDUklQVE9SX1BPT0xfQ1JFQVRFX0lORk8sCiAgICAgICAgLnBvb2xTaXplQ291bnQgPSAxLCAucFBvb2xTaXplcyA9ICZwc3osIC5tYXhTZXRzID0gMSB9OwogICAgVmtEZXNjcmlwdG9yUG9vbCBwb29sOyBDSyh2a0NyZWF0ZURlc2NyaXB0b3JQb29sKGMuZGV2LCAmZHBpLCBOVUxMLCAmcG9vbCkpOwogICAgVmtEZXNjcmlwdG9yU2V0QWxsb2NhdGVJbmZvIGRhaSA9IHsgLnNUeXBlID0gVktfU1RSVUNUVVJFX1RZUEVfREVTQ1JJUFRPUl9TRVRfQUxMT0NBVEVfSU5GTywKICAgICAgICAuZGVzY3JpcHRvclBvb2wgPSBwb29sLCAuZGVzY3JpcHRvclNldENvdW50ID0gMSwgLnBTZXRMYXlvdXRzID0gJmRzbCB9OwogICAgVmtEZXNjcmlwdG9yU2V0IGRzZXQ7IENLKHZrQWxsb2NhdGVEZXNjcmlwdG9yU2V0cyhjLmRldiwgJmRhaSwgJmRzZXQpKTsKICAgIEJ1ZiBzZXRbNF0gPSB7IGJhLCBiYiwgYmMsIGJwIH07CiAgICBWa1dyaXRlRGVzY3JpcHRvclNldCB3cls0XTsgVmtEZXNjcmlwdG9yQnVmZmVySW5mbyBpbls0XTsKICAgIGZvciAoaW50IGkgPSAwOyBpIDwgNDsgaSsrKSB7IGluW2ldLmJ1ZmZlciA9IHNldFtpXS5idWY7IGluW2ldLnJhbmdlID0gc2V0W2ldLnNpemU7CiAgICAgICAgd3JbaV0gPSAoVmtXcml0ZURlc2NyaXB0b3JTZXQpeyAuc1R5cGUgPSBWS19TVFJVQ1RVUkVfVFlQRV9XUklURV9ERVNDUklQVE9SX1NFVCwgLmRzdFNldCA9IGRzZXQsCiAgICAgICAgICAgIC5kc3RCaW5kaW5nID0gaSwgLmRlc2NyaXB0b3JDb3VudCA9IDEsIC5kZXNjcmlwdG9yVHlwZSA9IFZLX0RFU0NSSVBUT1JfVFlQRV9TVE9SQUdFX0JVRkZFUiwKICAgICAgICAgICAgLnBCdWZmZXJJbmZvID0gJmluW2ldIH07IH0KICAgIHZrVXBkYXRlRGVzY3JpcHRvclNldHMoYy5kZXYsIDQsIHdyLCAwLCBOVUxMKTsKICAgIEZJTEUgKmYgPSBmb3BlbigiaWdwdV9mcDE2X2dlbW0uc3B2IiwgInJiIik7IGlmICghZikgeyBmcHJpbnRmKHN0ZGVyciwgIm5vIHNwdlxuIik7IHJldHVybiAxOyB9CiAgICBmc2VlayhmLCAwLCBTRUVLX0VORCk7IGxvbmcgbiA9IGZ0ZWxsKGYpOyBmc2VlayhmLCAwLCBTRUVLX1NFVCk7CiAgICB1aW50MzJfdCAqY29kZSA9IG1hbGxvYyhuKTsgaWYgKGZyZWFkKGNvZGUsIDEsIG4sIGYpICE9IChzaXplX3QpbikgcmV0dXJuIDE7IGZjbG9zZShmKTsKICAgIFZrU2hhZGVyTW9kdWxlQ3JlYXRlSW5mbyBzbWkgPSB7IC5zVHlwZSA9IFZLX1NUUlVDVFVSRV9UWVBFX1NIQURFUl9NT0RVTEVfQ1JFQVRFX0lORk8sCiAgICAgICAgLmNvZGVTaXplID0gbiwgLnBDb2RlID0gY29kZSB9OwogICAgVmtTaGFkZXJNb2R1bGUgc207IENLKHZrQ3JlYXRlU2hhZGVyTW9kdWxlKGMuZGV2LCAmc21pLCBOVUxMLCAmc20pKTsKICAgIFZrQ29tcHV0ZVBpcGVsaW5lQ3JlYXRlSW5mbyBjcCA9IHsgLnNUeXBlID0gVktfU1RSVUNUVVJFX1RZUEVfQ09NUFVURV9QSVBFTElORV9DUkVBVEVfSU5GTywKICAgICAgICAuc3RhZ2UgPSB7IC5zVHlwZSA9IFZLX1NUUlVDVFVSRV9UWVBFX1BJUEVMSU5FX1NIQURFUl9TVEFHRV9DUkVBVEVfSU5GTywKICAgICAgICAgICAgICAgICAgIC5zdGFnZSA9IFZLX1NIQURFUl9TVEFHRV9DT01QVVRFX0JJVCwgLm1vZHVsZSA9IHNtLCAucE5hbWUgPSAibWFpbiIgfSwgLmxheW91dCA9IGxheSB9OwogICAgVmtQaXBlbGluZSBwaXBlOyBDSyh2a0NyZWF0ZUNvbXB1dGVQaXBlbGluZXMoYy5kZXYsIE5VTEwsIDEsICZjcCwgTlVMTCwgJnBpcGUpKTsKICAgIHByaW50ZigiUElQRUxJTkUgQ1JFQVRFRFxuIik7CiAgICBWa0NvbW1hbmRCdWZmZXJBbGxvY2F0ZUluZm8gY2FpID0geyAuc1R5cGUgPSBWS19TVFJVQ1RVUkVfVFlQRV9DT01NQU5EX0JVRkZFUl9BTExPQ0FURV9JTkZPLAogICAgICAgIC5jb21tYW5kUG9vbCA9IGMucG9vbCwgLmxldmVsID0gVktfQ09NTUFORF9CVUZGRVJfTEVWRUxfUFJJTUFSWSwgLmNvbW1hbmRCdWZmZXJDb3VudCA9IDEgfTsKICAgIFZrQ29tbWFuZEJ1ZmZlciBjbWQ7IENLKHZrQWxsb2NhdGVDb21tYW5kQnVmZmVycyhjLmRldiwgJmNhaSwgJmNtZCkpOwogICAgVmtDb21tYW5kQnVmZmVyQmVnaW5JbmZvIGJnaSA9IHsgLnNUeXBlID0gVktfU1RSVUNUVVJFX1RZUEVfQ09NTUFORF9CVUZGRVJfQkVHSU5fSU5GTyB9OwogICAgQ0sodmtCZWdpbkNvbW1hbmRCdWZmZXIoY21kLCAmYmdpKSk7CiAgICB2a0NtZEJpbmRQaXBlbGluZShjbWQsIFZLX1BJUEVMSU5FX0JJTkRfUE9JTlRfQ09NUFVURSwgcGlwZSk7CiAgICB2a0NtZEJpbmREZXNjcmlwdG9yU2V0cyhjbWQsIFZLX1BJUEVMSU5FX0JJTkRfUE9JTlRfQ09NUFVURSwgbGF5LCAwLCAxLCAmZHNldCwgMCwgTlVMTCk7CiAgICB2a0NtZERpc3BhdGNoKGNtZCwgKE4gKyAxNSkgLyAxNiwgKE0gKyAxNSkgLyAxNiwgMSk7CiAgICBDSyh2a0VuZENvbW1hbmRCdWZmZXIoY21kKSk7CiAgICBWa1N1Ym1pdEluZm8gc2kgPSB7IC5zVHlwZSA9IFZLX1NUUlVDVFVSRV9UWVBFX1NVQk1JVF9JTkZPLCAuY29tbWFuZEJ1ZmZlckNvdW50ID0gMSwgLnBDb21tYW5kQnVmZmVycyA9ICZjbWQgfTsKICAgIENLKHZrUXVldWVTdWJtaXQoYy5xLCAxLCAmc2ksIE5VTEwpKTsgQ0sodmtRdWV1ZVdhaXRJZGxlKGMucSkpOwogICAgcHJpbnRmKCJGSVJTVCBESVNQQVRDSCBSRVRVUk5FRFxuIik7CiAgICBmbG9hdCAqb3V0ID0gYmMucHRyOyBkb3VibGUgbWF4ZXJyID0gMDsKICAgIGZvciAoaW50IHQgPSAwOyB0IDwgNjQ7IHQrKykgewogICAgICAgIGludCByID0gKHQgKiAzNykgJSBNLCBjb2wgPSAodCAqIDUzKSAlIE47IGRvdWJsZSBhY2MgPSAwOwogICAgICAgIGZvciAoaW50IGsgPSAwOyBrIDwgSzsgaysrKSB7CiAgICAgICAgICAgIHVpbnQxNl90IGhhID0gQVtyICogSyArIGtdLCBoYiA9IEJbayAqIE4gKyBjb2xdOwogICAgICAgICAgICBpbnQgZWEgPSAoKGhhID4+IDEwKSAmIDB4MUYpLCBlYiA9ICgoaGIgPj4gMTApICYgMHgxRik7CiAgICAgICAgICAgIGRvdWJsZSB2YSA9ICgxLjAgKyAoaGEgJiAweDNGRikgLyAxMDI0LjApICogbGRleHAoMS4wLCBlYSAtIDE1KSAqICgoaGEgJiAweDgwMDApID8gLTEgOiAxKTsKICAgICAgICAgICAgZG91YmxlIHZiID0gKDEuMCArIChoYiAmIDB4M0ZGKSAvIDEwMjQuMCkgKiBsZGV4cCgxLjAsIGViIC0gMTUpICogKChoYiAmIDB4ODAwMCkgPyAtMSA6IDEpOwogICAgICAgICAgICBpZiAoZWEgPT0gMCkgdmEgPSAoKGhhICYgMHgzRkYpIC8gMTAyNC4wKSAqIGxkZXhwKDEuMCwgLTE0KSAqICgoaGEgJiAweDgwMDApID8gLTEgOiAxKTsKICAgICAgICAgICAgaWYgKGViID09IDApIHZiID0gKChoYiAmIDB4M0ZGKSAvIDEwMjQuMCkgKiBsZGV4cCgxLjAsIC0xNCkgKiAoKGhiICYgMHg4MDAwKSA/IC0xIDogMSk7CiAgICAgICAgICAgIGFjYyArPSB2YSAqIHZiOwogICAgICAgIH0KICAgICAgICBkb3VibGUgZSA9IGZhYnMob3V0W3IgKiBOICsgY29sXSAtIGFjYyk7IGlmIChlID4gbWF4ZXJyKSBtYXhlcnIgPSBlOwogICAgfQogICAgcHJpbnRmKCJGUDE2IEdFTU0gJWR4JWR4JWQ6IG1heCBlcnIgKDY0IHNhbXBsZXMpICUuNGcgLT4gJXNcbiIsIE0sIE4sIEssIG1heGVyciwgbWF4ZXJyIDwgMC4wNSA/ICJQQVNTIiA6ICJGQUlMIik7CiAgICBpZiAoZGF0YV9tb2RlICYmIGdldGVudigiQzdfQ0ZJTEUiKSkgewogICAgICAgIEZJTEUgKmZjID0gZm9wZW4oZ2V0ZW52KCJDN19DRklMRSIpLCAid2IiKTsKICAgICAgICBmd3JpdGUob3V0LCA0LCAoc2l6ZV90KU0gKiBOLCBmYyk7IGZjbG9zZShmYyk7CiAgICAgICAgcHJpbnRmKCJDIHdyaXR0ZW4gdG8gJXNcbiIsIGdldGVudigiQzdfQ0ZJTEUiKSk7CiAgICB9CiAgICBpZiAoZ3VhcmQpIHsgcHJpbnRmKCJHVUFSRCBTVE9QIChzaW5nbGUgZGlzcGF0Y2ggb25seSlcbiIpOyByZXR1cm4gbWF4ZXJyIDwgMC4wNSA/IDAgOiAxOyB9CiAgICBkb3VibGUgdDAgPSBub3dfcygpOyBpbnQgcmVwcyA9IDIwOwogICAgZm9yIChpbnQgaSA9IDA7IGkgPCByZXBzOyBpKyspIHsgQ0sodmtRdWV1ZVN1Ym1pdChjLnEsIDEsICZzaSwgTlVMTCkpOyBDSyh2a1F1ZXVlV2FpdElkbGUoYy5xKSk7IH0KICAgIGRvdWJsZSBkdCA9IChub3dfcygpIC0gdDApIC8gcmVwczsKICAgIHByaW50ZigidGltaW5nOiAlLjNmIG1zL2Rpc3BhdGNoIC0+ICUuMmYgR0ZMT1AvcyAob25lLXN1Ym1pdC1hdC1hLXRpbWU7IGNlaWxpbmcgcHJvYmUgc2hhcGUpXG4iLAogICAgICAgICAgIGR0ICogMTAwMCwgMi4wICogTSAqIE4gKiBLIC8gZHQgLyAxZTkpOwogICAgcmV0dXJuIG1heGVyciA8IDAuMDUgPyAwIDogMTsKfQo="))
rc, out = sh("glslangValidator -V igpu_fp16_gemm.comp -o igpu_fp16_gemm.spv 2>&1; "
             "gcc -O2 -Wall -o igpu_host_fixed igpu_host_fixed.c -lvulkan -lm 2>&1 | head; "
             "bash build_hip.sh 2>&1 | tail -2")
res['build_tail'] = out[-500:]
beat(f"build: {out[-200:]}")

beat("baseline health")
health('baseline')

# ---------- guarded retest: ONE dispatch, then stop ----------
beat("GUARDED RETEST: single dispatch on the iGPU (fixed host)")
rc, out = sh("./igpu_host_fixed", timeout=90, env={'C7_GUARD': '1'})
res['retest'] = {'rc': rc, 'out': out[-1500:]}
beat(f"retest rc={rc}: {[l for l in out.splitlines() if any(k in l for k in ('SELECTED','FEATURES','DEVICE CREATED','PIPELINE','FIRST DISPATCH','GEMM','GUARD','WALL'))]}")
healthy = health('post_retest')
landed = (rc == 0 and 'FIRST DISPATCH RETURNED' in out and 'PASS' in out)
res['vulkan_lane_landed'] = bool(landed and healthy)

if res['vulkan_lane_landed']:
    beat("lane landed; running C7 items")
    # ---- #1876 + #1939: timing curve over sizes ----
    curve = {}
    for S in (64, 128, 256, 512, 1024, 2048):
        rc, out = sh(f"./igpu_host_fixed -1 {S}", timeout=600)
        m = re.search(r"timing: ([0-9.]+) ms/dispatch -> ([0-9.]+) GFLOP/s", out)
        curve[str(S)] = {'ms': float(m.group(1)), 'gflops': float(m.group(2))} if m else {'raw': out[-200:]}
        beat(f"  S={S}: {curve[str(S)]}")
    res['i1876_1939_curve'] = curve
    health('post_curve')
    # ---- #1875: FP8-via-FP16 accuracy, iGPU lane vs native 9070 ----
    import torch
    import s3quant
    A5 = {}
    rng = np.random.default_rng(5)
    dists = {
        'normal_0.05': lambda n: rng.standard_normal(n) * 0.05,
        'normal_1.0': lambda n: rng.standard_normal(n),
        'heavy_tail': lambda n: np.sign(rng.standard_normal(n)) * np.abs(rng.standard_normal(n)) ** 3 * 0.1,
        'lognormal': lambda n: rng.lognormal(-2.0, 1.0, n) * np.where(rng.random(n) < 0.5, -1, 1),
    }
    S = 512
    for dname, gen in dists.items():
        try:
            A5[dname] = _run_dist(dname, gen, S, torch, beat)
        except Exception as ex:
            A5[dname] = {'error': str(ex)[:300]}
            beat(f"  #1875 {dname}: ERROR {str(ex)[:150]}")
    res['i1875'] = A5
    health('final')
else:
    beat("Vulkan lane did NOT land - recording wall; raw-HIP guarded attempt")
    res['vulkan_wall'] = res['retest']['out']
    rc, out = sh("rocminfo 2>/dev/null | grep -E '^  Name:' ", timeout=60, cwd="/tmp")
    archs = [l.split('Name:')[1].strip() for l in out.splitlines()]
    gpus = [a for a in archs if a.startswith('gfx')]
    res['hip_gpu_order'] = gpus
    if 'gfx1036' in gpus:
        ordinal = gpus.index('gfx1036')
        rc, out = sh(f"./raw_hip_igpu {ordinal} 256", timeout=90)
        res['raw_hip'] = {'ordinal': ordinal, 'rc': rc, 'out': out[-600:]}
        beat(f"raw-HIP ordinal {ordinal}: rc={rc} {out[-200:]}")
        health('post_raw_hip')
    else:
        res['raw_hip'] = 'gfx1036 not found in rocminfo GPU order'

with open(os.path.join(OUT, 's3_c7.json'), 'w') as f:
    json.dump(res, f, indent=1, default=str)
print("LANDED:", res.get('vulkan_lane_landed'), flush=True)
beat("s3 c7 complete")
