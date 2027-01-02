#!/usr/bin/env python3
"""Battery session 3 - C1 legs (Vulkan FP8 harness, directed variants).
QUEUE order: 354, 447, 546, 547, 655, 708, then siblings 1755, 1754,
1792, 1860, 1916, and the record-based verdicts 1700, 1701, 1791.
The native-FP8 shader grading leg is NOT in this job (compiler wall,
session 2; stays QUEUED per Cory's staging call)."""
import base64, hashlib, json, os, re, shutil, subprocess, sys, time
_VENV = os.path.expanduser("~/torch211-venv/bin/python")
if "torch211-venv" not in sys.executable and os.path.exists(_VENV):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)] + sys.argv[1:])
import numpy as np

OUT = os.path.expanduser("~/battery-out")
WORK = os.path.join(OUT, "s3", "c1work")
ZB = os.path.expanduser("~/fp8-2000-run-zb/c1_vulkan")
os.makedirs(WORK, exist_ok=True)
sys.path.insert(0, os.path.join(OUT, "s3", "refs"))
res = {"boundary": {"device": "RX 9070 XT gfx1201 via RADV Vulkan "
                    "(device selected by name in the host)",
                    "stack": "glslangValidator 15.1.0, SPIRV-Tools v2025.1, "
                             "RADV (vulkaninfo apiVersion 1.4.318)",
                    "date": time.strftime("%Y-%m-%d %H:%M %Z"),
                    "counting_basis": "tops_v1"}}
def beat(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)
def sh(cmd, timeout=300, cwd=WORK, env=None):
    e = dict(os.environ)
    if env: e.update(env)
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True,
                           timeout=timeout, cwd=cwd, env=e)
        return r.returncode, r.stdout + r.stderr
    except subprocess.TimeoutExpired:
        return -9, "TIMEOUT"
def med_disp(out):
    ds = [float(m.group(1)) for m in re.finditer(r"DISP ([0-9.]+)", out)]
    return sorted(ds)[len(ds) // 2] if ds else None, ds
def tf_of(ms, M, N, K):
    return 2.0 * M * N * K / (ms * 1e-3) / 1e12 if ms else None

beat("setup: copy harness, write lab host, build")
for f in os.listdir(ZB):
    if f.endswith(('.comp', '.glsl', '.c', '.sh')):
        shutil.copy(os.path.join(ZB, f), os.path.join(WORK, f))
with open(os.path.join(WORK, 'vk_lab.c'), 'wb') as f:
    f.write(base64.b64decode("LyogdmtfbGFiLmMgLSBiYXR0ZXJ5IHNlc3Npb24gMyBDMSBsYWIgaG9zdCAoVnVsa2FuIEZQOCBkaXJlY3RlZCB2YXJpYW50cykuCiAqIE1vZGVzOgogKiAgIGdlbW0gPHNwdj4gPE0+IDxOPiA8Sz4gPHJlcHM+IDxwdXNoOjB8MT4gPGR1bXB8LT4gW2NvbWJpbmVdIFttaXNhbGlnbiBCXQogKiAgICAgICAgW3JlcXN1YiBOXQogKiAgICAgYmluZGluZ3M6IDAgQSBjb2RlcyhwYWNrZWQpLCAxIEIgY29kZXMocGFja2VkKSwgMiBMVVQgZmxvYXRbMjU2XSwKICogICAgIDMgQyBvdXQgZmxvYXRbTSpOXSwgNCBwYXJhbXMge00sTixLLHNBLHNCfSAob3IgcHVzaCBjb25zdGFudHMpLgogKiAgICAgQ29kZXMgYXJlIGdlbmVyYXRlZCBkZXRlcm1pbmlzdGljYWxseSAoTENHKSBob3N0LXNpZGUuCiAqICAgICBQcmludHMgb25lICJESVNQIG1zIiBsaW5lIHBlciB0aW1lZCBkaXNwYXRjaCAoYWZ0ZXIgMyB3YXJtdXBzKSwKICogICAgIHBsdXMgU0VUVVAgbGluZXMuIGNvbWJpbmU6IGFsbCBidWZmZXJzIGNhcnZlZCBmcm9tIG9uZSBhbGxvY2F0aW9uCiAqICAgICBhdCBtaW5TdG9yYWdlQnVmZmVyT2Zmc2V0QWxpZ25tZW50LWFsaWduZWQgb2Zmc2V0cy4gbWlzYWxpZ246CiAqICAgICBhZGQgQiBleHRyYSBieXRlcyB0byBiaW5kaW5nLTEncyBvZmZzZXQgKHVzYWdlLWVycm9yIHByb2JlKS4KICogICBjb252ZXJ0IDxzcHY+IDxpbi5iaW4gZjMyW10+IDxvdXQuYmluPgogKiAgICAgZnA4X2NvbnZlcnQuY29tcCBiaW5kaW5ncyAoNykuIG91dC5iaW46IGNvZGVzIHBhY2tlZCB1MzJbXSwKICogICAgIHRoZW4gcm91bmR0cmlwIGYzMltdLCB0aGVuIGFic2VyciBmMzJbXS4KICogICBjb2xkIDxzcHY+IDxjYWNoZWZpbGV8LT4gPHByZXdhcm06MHwxPgogKiAgICAgcGhhc2UgdGltaW5ncyBmb3IgYSAyNTZeMyBnZW1tIHBpcGVsaW5lOiBpbnN0YW5jZSwgZGV2aWNlLAogKiAgICAgbW9kdWxlLCBwaXBlbGluZSBjcmVhdGUsIGZpcnN0IGRpc3BhdGNoLCBzZWNvbmQsIHN0ZWFkeSBtZWRpYW4uCiAqIERldmljZTogZmlyc3Qgd2hvc2UgbmFtZSBjb250YWlucyAiOTA3MCIgKGFyZ3Ygb3ZlcnJpZGUgREVWTkFNRSBlbnYpLgogKi8KI2luY2x1ZGUgPHN0ZGlvLmg+CiNpbmNsdWRlIDxzdGRsaWIuaD4KI2luY2x1ZGUgPHN0cmluZy5oPgojaW5jbHVkZSA8bWF0aC5oPgojaW5jbHVkZSA8dGltZS5oPgojaW5jbHVkZSA8dnVsa2FuL3Z1bGthbi5oPgojZGVmaW5lIENLKHgpIGRvIHsgVmtSZXN1bHQgciA9ICh4KTsgaWYgKHIgIT0gVktfU1VDQ0VTUykgeyBcCiAgICBmcHJpbnRmKHN0ZGVyciwgIlZLRkFJTCAlZCBsaW5lICVkXG4iLCByLCBfX0xJTkVfXyk7IGV4aXQoMik7IH0gfSB3aGlsZSAoMCkKCnN0YXRpYyBkb3VibGUgbm93X21zKHZvaWQpIHsgc3RydWN0IHRpbWVzcGVjIHRzOyBjbG9ja19nZXR0aW1lKENMT0NLX01PTk9UT05JQywgJnRzKTsKICAgIHJldHVybiB0cy50dl9zZWMgKiAxZTMgKyB0cy50dl9uc2VjICogMWUtNjsgfQoKdHlwZWRlZiBzdHJ1Y3QgeyBWa0RldmljZSBkZXY7IFZrUGh5c2ljYWxEZXZpY2UgcGh5czsgVmtRdWV1ZSBxOyB1aW50MzJfdCBxZmFtOwogICAgICAgICAgICAgICAgIFZrQ29tbWFuZFBvb2wgcG9vbDsgfSBDdHg7CnR5cGVkZWYgc3RydWN0IHsgVmtCdWZmZXIgYnVmOyBWa0RldmljZU1lbW9yeSBtZW07IHZvaWQgKnB0cjsgVmtEZXZpY2VTaXplIHNpemUsIG9mZjsgfSBCdWY7CgpzdGF0aWMgdWludDMyX3QgZmluZF9tZW0oVmtQaHlzaWNhbERldmljZSBwLCB1aW50MzJfdCB0YiwgVmtNZW1vcnlQcm9wZXJ0eUZsYWdzIHcpIHsKICAgIFZrUGh5c2ljYWxEZXZpY2VNZW1vcnlQcm9wZXJ0aWVzIG1wOyB2a0dldFBoeXNpY2FsRGV2aWNlTWVtb3J5UHJvcGVydGllcyhwLCAmbXApOwogICAgZm9yICh1aW50MzJfdCBpID0gMDsgaSA8IG1wLm1lbW9yeVR5cGVDb3VudDsgaSsrKQogICAgICAgIGlmICgodGIgJiAoMXUgPDwgaSkpICYmIChtcC5tZW1vcnlUeXBlc1tpXS5wcm9wZXJ0eUZsYWdzICYgdykgPT0gdykgcmV0dXJuIGk7CiAgICBmcHJpbnRmKHN0ZGVyciwgIm5vIG1lbW9yeSB0eXBlXG4iKTsgZXhpdCgyKTsKfQpzdGF0aWMgQ3R4IG1rY3R4KGNvbnN0IGNoYXIgKipleHRzLCBpbnQgbmV4dHMsIHZvaWQgKmRldl9wbmV4dCkgewogICAgQ3R4IGM7IG1lbXNldCgmYywgMCwgc2l6ZW9mIGMpOwogICAgVmtBcHBsaWNhdGlvbkluZm8gYXBwID0geyAuc1R5cGUgPSBWS19TVFJVQ1RVUkVfVFlQRV9BUFBMSUNBVElPTl9JTkZPLAogICAgICAgIC5hcGlWZXJzaW9uID0gVktfQVBJX1ZFUlNJT05fMV8zIH07CiAgICBWa0luc3RhbmNlQ3JlYXRlSW5mbyBpY2kgPSB7IC5zVHlwZSA9IFZLX1NUUlVDVFVSRV9UWVBFX0lOU1RBTkNFX0NSRUFURV9JTkZPLAogICAgICAgIC5wQXBwbGljYXRpb25JbmZvID0gJmFwcCB9OwogICAgVmtJbnN0YW5jZSBpbnN0OyBDSyh2a0NyZWF0ZUluc3RhbmNlKCZpY2ksIE5VTEwsICZpbnN0KSk7CiAgICB1aW50MzJfdCBuZCA9IDA7IENLKHZrRW51bWVyYXRlUGh5c2ljYWxEZXZpY2VzKGluc3QsICZuZCwgTlVMTCkpOwogICAgVmtQaHlzaWNhbERldmljZSAqZHMgPSBjYWxsb2MobmQsIHNpemVvZiAqZHMpOwogICAgQ0sodmtFbnVtZXJhdGVQaHlzaWNhbERldmljZXMoaW5zdCwgJm5kLCBkcykpOwogICAgY29uc3QgY2hhciAqd2FudCA9IGdldGVudigiREVWTkFNRSIpOyBpZiAoIXdhbnQpIHdhbnQgPSAiOTA3MCI7CiAgICBjLnBoeXMgPSBkc1swXTsKICAgIGZvciAodWludDMyX3QgaSA9IDA7IGkgPCBuZDsgaSsrKSB7CiAgICAgICAgVmtQaHlzaWNhbERldmljZVByb3BlcnRpZXMgcHI7IHZrR2V0UGh5c2ljYWxEZXZpY2VQcm9wZXJ0aWVzKGRzW2ldLCAmcHIpOwogICAgICAgIHByaW50ZigiREVWICV1ICVzXG4iLCBpLCBwci5kZXZpY2VOYW1lKTsKICAgICAgICBpZiAoc3Ryc3RyKHByLmRldmljZU5hbWUsIHdhbnQpKSBjLnBoeXMgPSBkc1tpXTsKICAgIH0KICAgIFZrUGh5c2ljYWxEZXZpY2VQcm9wZXJ0aWVzIHByOyB2a0dldFBoeXNpY2FsRGV2aWNlUHJvcGVydGllcyhjLnBoeXMsICZwcik7CiAgICBwcmludGYoIlVTSU5HICVzXG4iLCBwci5kZXZpY2VOYW1lKTsKICAgIHVpbnQzMl90IG5xID0gMDsgdmtHZXRQaHlzaWNhbERldmljZVF1ZXVlRmFtaWx5UHJvcGVydGllcyhjLnBoeXMsICZucSwgTlVMTCk7CiAgICBWa1F1ZXVlRmFtaWx5UHJvcGVydGllcyAqcWYgPSBjYWxsb2MobnEsIHNpemVvZiAqcWYpOwogICAgdmtHZXRQaHlzaWNhbERldmljZVF1ZXVlRmFtaWx5UHJvcGVydGllcyhjLnBoeXMsICZucSwgcWYpOwogICAgZm9yICh1aW50MzJfdCBpID0gMDsgaSA8IG5xOyBpKyspCiAgICAgICAgaWYgKHFmW2ldLnF1ZXVlRmxhZ3MgJiBWS19RVUVVRV9DT01QVVRFX0JJVCkgeyBjLnFmYW0gPSBpOyBicmVhazsgfQogICAgZmxvYXQgcHJpbyA9IDEuMGY7CiAgICBWa0RldmljZVF1ZXVlQ3JlYXRlSW5mbyBxY2kgPSB7IC5zVHlwZSA9IFZLX1NUUlVDVFVSRV9UWVBFX0RFVklDRV9RVUVVRV9DUkVBVEVfSU5GTywKICAgICAgICAucXVldWVGYW1pbHlJbmRleCA9IGMucWZhbSwgLnF1ZXVlQ291bnQgPSAxLCAucFF1ZXVlUHJpb3JpdGllcyA9ICZwcmlvIH07CiAgICBWa0RldmljZUNyZWF0ZUluZm8gZGNpID0geyAuc1R5cGUgPSBWS19TVFJVQ1RVUkVfVFlQRV9ERVZJQ0VfQ1JFQVRFX0lORk8sCiAgICAgICAgLnF1ZXVlQ3JlYXRlSW5mb0NvdW50ID0gMSwgLnBRdWV1ZUNyZWF0ZUluZm9zID0gJnFjaSwKICAgICAgICAuZW5hYmxlZEV4dGVuc2lvbkNvdW50ID0gbmV4dHMsIC5wcEVuYWJsZWRFeHRlbnNpb25OYW1lcyA9IGV4dHMsCiAgICAgICAgLnBOZXh0ID0gZGV2X3BuZXh0IH07CiAgICBDSyh2a0NyZWF0ZURldmljZShjLnBoeXMsICZkY2ksIE5VTEwsICZjLmRldikpOwogICAgdmtHZXREZXZpY2VRdWV1ZShjLmRldiwgYy5xZmFtLCAwLCAmYy5xKTsKICAgIFZrQ29tbWFuZFBvb2xDcmVhdGVJbmZvIGNwaSA9IHsgLnNUeXBlID0gVktfU1RSVUNUVVJFX1RZUEVfQ09NTUFORF9QT09MX0NSRUFURV9JTkZPLAogICAgICAgIC5xdWV1ZUZhbWlseUluZGV4ID0gYy5xZmFtIH07CiAgICBDSyh2a0NyZWF0ZUNvbW1hbmRQb29sKGMuZGV2LCAmY3BpLCBOVUxMLCAmYy5wb29sKSk7CiAgICByZXR1cm4gYzsKfQpzdGF0aWMgQnVmIG1rYnVmKEN0eCAqYywgVmtEZXZpY2VTaXplIHN6KSB7CiAgICBCdWYgYjsgYi5zaXplID0gc3o7IGIub2ZmID0gMDsKICAgIFZrQnVmZmVyQ3JlYXRlSW5mbyBiaSA9IHsgLnNUeXBlID0gVktfU1RSVUNUVVJFX1RZUEVfQlVGRkVSX0NSRUFURV9JTkZPLCAuc2l6ZSA9IHN6LAogICAgICAgIC51c2FnZSA9IFZLX0JVRkZFUl9VU0FHRV9TVE9SQUdFX0JVRkZFUl9CSVQsIC5zaGFyaW5nTW9kZSA9IFZLX1NIQVJJTkdfTU9ERV9FWENMVVNJVkUgfTsKICAgIENLKHZrQ3JlYXRlQnVmZmVyKGMtPmRldiwgJmJpLCBOVUxMLCAmYi5idWYpKTsKICAgIFZrTWVtb3J5UmVxdWlyZW1lbnRzIG1yOyB2a0dldEJ1ZmZlck1lbW9yeVJlcXVpcmVtZW50cyhjLT5kZXYsIGIuYnVmLCAmbXIpOwogICAgVmtNZW1vcnlBbGxvY2F0ZUluZm8gYWkgPSB7IC5zVHlwZSA9IFZLX1NUUlVDVFVSRV9UWVBFX01FTU9SWV9BTExPQ0FURV9JTkZPLAogICAgICAgIC5hbGxvY2F0aW9uU2l6ZSA9IG1yLnNpemUsIC5tZW1vcnlUeXBlSW5kZXggPSBmaW5kX21lbShjLT5waHlzLCBtci5tZW1vcnlUeXBlQml0cywKICAgICAgICAgICAgVktfTUVNT1JZX1BST1BFUlRZX0hPU1RfVklTSUJMRV9CSVQgfCBWS19NRU1PUllfUFJPUEVSVFlfSE9TVF9DT0hFUkVOVF9CSVQpIH07CiAgICBDSyh2a0FsbG9jYXRlTWVtb3J5KGMtPmRldiwgJmFpLCBOVUxMLCAmYi5tZW0pKTsKICAgIENLKHZrQmluZEJ1ZmZlck1lbW9yeShjLT5kZXYsIGIuYnVmLCBiLm1lbSwgMCkpOwogICAgQ0sodmtNYXBNZW1vcnkoYy0+ZGV2LCBiLm1lbSwgMCwgc3osIDAsICZiLnB0cikpOwogICAgbWVtc2V0KGIucHRyLCAwLCBzeik7CiAgICByZXR1cm4gYjsKfQpzdGF0aWMgdWludDMyX3QgKmxvYWRfc3B2KGNvbnN0IGNoYXIgKnBhdGgsIGxvbmcgKm4pIHsKICAgIEZJTEUgKmYgPSBmb3BlbihwYXRoLCAicmIiKTsgaWYgKCFmKSB7IGZwcmludGYoc3RkZXJyLCAibm8gc3B2ICVzXG4iLCBwYXRoKTsgZXhpdCgyKTsgfQogICAgZnNlZWsoZiwgMCwgU0VFS19FTkQpOyAqbiA9IGZ0ZWxsKGYpOyBmc2VlayhmLCAwLCBTRUVLX1NFVCk7CiAgICB1aW50MzJfdCAqY29kZSA9IG1hbGxvYygqbik7CiAgICBpZiAoZnJlYWQoY29kZSwgMSwgKm4sIGYpICE9IChzaXplX3QpKm4pIGV4aXQoMik7CiAgICBmY2xvc2UoZik7IHJldHVybiBjb2RlOwp9CnN0YXRpYyBmbG9hdCBlNG0zZm5fZGVjb2RlKGludCBjb2RlKSB7CiAgICBpbnQgcyA9IChjb2RlICYgMHg4MCkgPyAtMSA6IDEsIGUgPSAoY29kZSA+PiAzKSAmIDB4RiwgbSA9IGNvZGUgJiAweDc7CiAgICBpZiAoZSA9PSAweEYgJiYgbSA9PSAweDcpIHJldHVybiBOQU47CiAgICBpZiAoZSA9PSAwKSByZXR1cm4gcyAqIChtIC8gOC4wZikgKiBwb3dmKDIsIC02KTsKICAgIHJldHVybiBzICogKDEuMGYgKyBtIC8gOC4wZikgKiBwb3dmKDIsIGUgLSA3KTsKfQpzdGF0aWMgVmtQaXBlbGluZSBta3BpcGUoQ3R4ICpjLCBjb25zdCBjaGFyICpzcHYsIFZrUGlwZWxpbmVMYXlvdXQgbGF5LAogICAgICAgICAgICAgICAgICAgICAgICAgVmtQaXBlbGluZUNhY2hlIGNhY2hlLCBpbnQgcmVxc3ViKSB7CiAgICBsb25nIG47IHVpbnQzMl90ICpjb2RlID0gbG9hZF9zcHYoc3B2LCAmbik7CiAgICBWa1NoYWRlck1vZHVsZUNyZWF0ZUluZm8gc21pID0geyAuc1R5cGUgPSBWS19TVFJVQ1RVUkVfVFlQRV9TSEFERVJfTU9EVUxFX0NSRUFURV9JTkZPLAogICAgICAgIC5jb2RlU2l6ZSA9IG4sIC5wQ29kZSA9IGNvZGUgfTsKICAgIFZrU2hhZGVyTW9kdWxlIHNtOyBDSyh2a0NyZWF0ZVNoYWRlck1vZHVsZShjLT5kZXYsICZzbWksIE5VTEwsICZzbSkpOwogICAgVmtQaXBlbGluZVNoYWRlclN0YWdlUmVxdWlyZWRTdWJncm91cFNpemVDcmVhdGVJbmZvIHJzeiA9IHsKICAgICAgICAuc1R5cGUgPSBWS19TVFJVQ1RVUkVfVFlQRV9QSVBFTElORV9TSEFERVJfU1RBR0VfUkVRVUlSRURfU1VCR1JPVVBfU0laRV9DUkVBVEVfSU5GTywKICAgICAgICAucmVxdWlyZWRTdWJncm91cFNpemUgPSAodWludDMyX3QpcmVxc3ViIH07CiAgICBWa0NvbXB1dGVQaXBlbGluZUNyZWF0ZUluZm8gY3AgPSB7IC5zVHlwZSA9IFZLX1NUUlVDVFVSRV9UWVBFX0NPTVBVVEVfUElQRUxJTkVfQ1JFQVRFX0lORk8sCiAgICAgICAgLnN0YWdlID0geyAuc1R5cGUgPSBWS19TVFJVQ1RVUkVfVFlQRV9QSVBFTElORV9TSEFERVJfU1RBR0VfQ1JFQVRFX0lORk8sCiAgICAgICAgICAgICAgICAgICAuc3RhZ2UgPSBWS19TSEFERVJfU1RBR0VfQ09NUFVURV9CSVQsIC5tb2R1bGUgPSBzbSwgLnBOYW1lID0gIm1haW4iLAogICAgICAgICAgICAgICAgICAgLnBOZXh0ID0gcmVxc3ViID8gJnJzeiA6IE5VTEwgfSwKICAgICAgICAubGF5b3V0ID0gbGF5IH07CiAgICBWa1BpcGVsaW5lIHBpcGU7CiAgICBWa1Jlc3VsdCByID0gdmtDcmVhdGVDb21wdXRlUGlwZWxpbmVzKGMtPmRldiwgY2FjaGUsIDEsICZjcCwgTlVMTCwgJnBpcGUpOwogICAgaWYgKHIgIT0gVktfU1VDQ0VTUykgeyBwcmludGYoIlBJUEVGQUlMICVkXG4iLCByKTsgZXhpdCgzKTsgfQogICAgcmV0dXJuIHBpcGU7Cn0KLyogcmVjb3JkICsgc3VibWl0ICsgd2FpdCBvbmUgZGlzcGF0Y2g7IHJldHVybnMgd2FsbCBtcyAqLwpzdGF0aWMgZG91YmxlIGRpc3BhdGNoKEN0eCAqYywgVmtQaXBlbGluZSBwaXBlLCBWa1BpcGVsaW5lTGF5b3V0IGxheSwKICAgICAgICAgICAgICAgICAgICAgICBWa0Rlc2NyaXB0b3JTZXQgZHMsIHVpbnQzMl90IGd4LCB1aW50MzJfdCBneSwKICAgICAgICAgICAgICAgICAgICAgICBjb25zdCB2b2lkICpwdXNoLCB1aW50MzJfdCBwdXNoc3opIHsKICAgIFZrQ29tbWFuZEJ1ZmZlckFsbG9jYXRlSW5mbyBjYWkgPSB7IC5zVHlwZSA9IFZLX1NUUlVDVFVSRV9UWVBFX0NPTU1BTkRfQlVGRkVSX0FMTE9DQVRFX0lORk8sCiAgICAgICAgLmNvbW1hbmRQb29sID0gYy0+cG9vbCwgLmxldmVsID0gVktfQ09NTUFORF9CVUZGRVJfTEVWRUxfUFJJTUFSWSwgLmNvbW1hbmRCdWZmZXJDb3VudCA9IDEgfTsKICAgIFZrQ29tbWFuZEJ1ZmZlciBjbWQ7IENLKHZrQWxsb2NhdGVDb21tYW5kQnVmZmVycyhjLT5kZXYsICZjYWksICZjbWQpKTsKICAgIFZrQ29tbWFuZEJ1ZmZlckJlZ2luSW5mbyBiZ2kgPSB7IC5zVHlwZSA9IFZLX1NUUlVDVFVSRV9UWVBFX0NPTU1BTkRfQlVGRkVSX0JFR0lOX0lORk8gfTsKICAgIENLKHZrQmVnaW5Db21tYW5kQnVmZmVyKGNtZCwgJmJnaSkpOwogICAgdmtDbWRCaW5kUGlwZWxpbmUoY21kLCBWS19QSVBFTElORV9CSU5EX1BPSU5UX0NPTVBVVEUsIHBpcGUpOwogICAgaWYgKGRzKSB2a0NtZEJpbmREZXNjcmlwdG9yU2V0cyhjbWQsIFZLX1BJUEVMSU5FX0JJTkRfUE9JTlRfQ09NUFVURSwgbGF5LCAwLCAxLCAmZHMsIDAsIE5VTEwpOwogICAgaWYgKHB1c2gpIHZrQ21kUHVzaENvbnN0YW50cyhjbWQsIGxheSwgVktfU0hBREVSX1NUQUdFX0NPTVBVVEVfQklULCAwLCBwdXNoc3osIHB1c2gpOwogICAgdmtDbWREaXNwYXRjaChjbWQsIGd4LCBneSwgMSk7CiAgICBDSyh2a0VuZENvbW1hbmRCdWZmZXIoY21kKSk7CiAgICBWa1N1Ym1pdEluZm8gc2kgPSB7IC5zVHlwZSA9IFZLX1NUUlVDVFVSRV9UWVBFX1NVQk1JVF9JTkZPLAogICAgICAgIC5jb21tYW5kQnVmZmVyQ291bnQgPSAxLCAucENvbW1hbmRCdWZmZXJzID0gJmNtZCB9OwogICAgZG91YmxlIHQwID0gbm93X21zKCk7CiAgICBDSyh2a1F1ZXVlU3VibWl0KGMtPnEsIDEsICZzaSwgTlVMTCkpOyBDSyh2a1F1ZXVlV2FpdElkbGUoYy0+cSkpOwogICAgZG91YmxlIGR0ID0gbm93X21zKCkgLSB0MDsKICAgIHZrRnJlZUNvbW1hbmRCdWZmZXJzKGMtPmRldiwgYy0+cG9vbCwgMSwgJmNtZCk7CiAgICByZXR1cm4gZHQ7Cn0Kc3RhdGljIFZrRGVzY3JpcHRvclNldExheW91dCBta2xheW91dChDdHggKmMsIGludCBuYiwgaW50IHB1c2gpIHsKICAgIFZrRGVzY3JpcHRvclNldExheW91dEJpbmRpbmcgKmJpbmRzID0gY2FsbG9jKG5iLCBzaXplb2YgKmJpbmRzKTsKICAgIGZvciAoaW50IGkgPSAwOyBpIDwgbmI7IGkrKykgeyBiaW5kc1tpXS5iaW5kaW5nID0gaTsKICAgICAgICBiaW5kc1tpXS5kZXNjcmlwdG9yVHlwZSA9IFZLX0RFU0NSSVBUT1JfVFlQRV9TVE9SQUdFX0JVRkZFUjsKICAgICAgICBiaW5kc1tpXS5kZXNjcmlwdG9yQ291bnQgPSAxOyBiaW5kc1tpXS5zdGFnZUZsYWdzID0gVktfU0hBREVSX1NUQUdFX0NPTVBVVEVfQklUOyB9CiAgICBWa0Rlc2NyaXB0b3JTZXRMYXlvdXRDcmVhdGVJbmZvIGRsaSA9IHsgLnNUeXBlID0gVktfU1RSVUNUVVJFX1RZUEVfREVTQ1JJUFRPUl9TRVRfTEFZT1VUX0NSRUFURV9JTkZPLAogICAgICAgIC5iaW5kaW5nQ291bnQgPSBuYiwgLnBCaW5kaW5ncyA9IGJpbmRzIH07CiAgICBWa0Rlc2NyaXB0b3JTZXRMYXlvdXQgZHNsOyBDSyh2a0NyZWF0ZURlc2NyaXB0b3JTZXRMYXlvdXQoYy0+ZGV2LCAmZGxpLCBOVUxMLCAmZHNsKSk7CiAgICByZXR1cm4gZHNsOwp9CnN0YXRpYyBWa1BpcGVsaW5lTGF5b3V0IG1rbGF5KEN0eCAqYywgVmtEZXNjcmlwdG9yU2V0TGF5b3V0IGRzbCwgaW50IHB1c2gsIHVpbnQzMl90IHB1c2hzeikgewogICAgVmtQdXNoQ29uc3RhbnRSYW5nZSBwY3IgPSB7IC5zdGFnZUZsYWdzID0gVktfU0hBREVSX1NUQUdFX0NPTVBVVEVfQklULAogICAgICAgIC5vZmZzZXQgPSAwLCAuc2l6ZSA9IHB1c2hzeiB9OwogICAgVmtQaXBlbGluZUxheW91dENyZWF0ZUluZm8gcGxpID0geyAuc1R5cGUgPSBWS19TVFJVQ1RVUkVfVFlQRV9QSVBFTElORV9MQVlPVVRfQ1JFQVRFX0lORk8sCiAgICAgICAgLnNldExheW91dENvdW50ID0gMSwgLnBTZXRMYXlvdXRzID0gJmRzbCwKICAgICAgICAucHVzaENvbnN0YW50UmFuZ2VDb3VudCA9IHB1c2ggPyAxdSA6IDB1LCAucFB1c2hDb25zdGFudFJhbmdlcyA9IHB1c2ggPyAmcGNyIDogTlVMTCB9OwogICAgVmtQaXBlbGluZUxheW91dCBsYXk7IENLKHZrQ3JlYXRlUGlwZWxpbmVMYXlvdXQoYy0+ZGV2LCAmcGxpLCBOVUxMLCAmbGF5KSk7CiAgICByZXR1cm4gbGF5Owp9CnN0YXRpYyBWa0Rlc2NyaXB0b3JTZXQgbWtzZXQoQ3R4ICpjLCBWa0Rlc2NyaXB0b3JTZXRMYXlvdXQgZHNsLCBCdWYgKmJ1ZnMsIGludCBuYikgewogICAgVmtEZXNjcmlwdG9yUG9vbFNpemUgcHN6ID0geyAudHlwZSA9IFZLX0RFU0NSSVBUT1JfVFlQRV9TVE9SQUdFX0JVRkZFUiwKICAgICAgICAuZGVzY3JpcHRvckNvdW50ID0gKHVpbnQzMl90KW5iIH07CiAgICBWa0Rlc2NyaXB0b3JQb29sQ3JlYXRlSW5mbyBkcGkgPSB7IC5zVHlwZSA9IFZLX1NUUlVDVFVSRV9UWVBFX0RFU0NSSVBUT1JfUE9PTF9DUkVBVEVfSU5GTywKICAgICAgICAucG9vbFNpemVDb3VudCA9IDEsIC5wUG9vbFNpemVzID0gJnBzeiwgLm1heFNldHMgPSAxIH07CiAgICBWa0Rlc2NyaXB0b3JQb29sIHBvb2w7IENLKHZrQ3JlYXRlRGVzY3JpcHRvclBvb2woYy0+ZGV2LCAmZHBpLCBOVUxMLCAmcG9vbCkpOwogICAgVmtEZXNjcmlwdG9yU2V0QWxsb2NhdGVJbmZvIGRhaSA9IHsgLnNUeXBlID0gVktfU1RSVUNUVVJFX1RZUEVfREVTQ1JJUFRPUl9TRVRfQUxMT0NBVEVfSU5GTywKICAgICAgICAuZGVzY3JpcHRvclBvb2wgPSBwb29sLCAuZGVzY3JpcHRvclNldENvdW50ID0gMSwgLnBTZXRMYXlvdXRzID0gJmRzbCB9OwogICAgVmtEZXNjcmlwdG9yU2V0IGRzZXQ7IENLKHZrQWxsb2NhdGVEZXNjcmlwdG9yU2V0cyhjLT5kZXYsICZkYWksICZkc2V0KSk7CiAgICBWa1dyaXRlRGVzY3JpcHRvclNldCAqd3IgPSBjYWxsb2MobmIsIHNpemVvZiAqd3IpOwogICAgVmtEZXNjcmlwdG9yQnVmZmVySW5mbyAqaW4gPSBjYWxsb2MobmIsIHNpemVvZiAqaW4pOwogICAgZm9yIChpbnQgaSA9IDA7IGkgPCBuYjsgaSsrKSB7IGluW2ldLmJ1ZmZlciA9IGJ1ZnNbaV0uYnVmOyBpbltpXS5vZmZzZXQgPSBidWZzW2ldLm9mZjsKICAgICAgICBpbltpXS5yYW5nZSA9IGJ1ZnNbaV0uc2l6ZTsKICAgICAgICB3cltpXSA9IChWa1dyaXRlRGVzY3JpcHRvclNldCl7IC5zVHlwZSA9IFZLX1NUUlVDVFVSRV9UWVBFX1dSSVRFX0RFU0NSSVBUT1JfU0VULAogICAgICAgICAgICAuZHN0U2V0ID0gZHNldCwgLmRzdEJpbmRpbmcgPSBpLCAuZGVzY3JpcHRvckNvdW50ID0gMSwKICAgICAgICAgICAgLmRlc2NyaXB0b3JUeXBlID0gVktfREVTQ1JJUFRPUl9UWVBFX1NUT1JBR0VfQlVGRkVSLCAucEJ1ZmZlckluZm8gPSAmaW5baV0gfTsgfQogICAgdmtVcGRhdGVEZXNjcmlwdG9yU2V0cyhjLT5kZXYsIG5iLCB3ciwgMCwgTlVMTCk7CiAgICByZXR1cm4gZHNldDsKfQoKc3RhdGljIGludCBtb2RlX2dlbW0oaW50IGFyZ2MsIGNoYXIgKiphcmd2KSB7CiAgICAvKiBnZW1tIHNwdiBNIE4gSyByZXBzIHB1c2ggZHVtcCBbY29tYmluZV0gW21pc2FsaWduXSBbcmVxc3ViXSAqLwogICAgY29uc3QgY2hhciAqc3B2ID0gYXJndlsyXTsKICAgIGludCBNID0gYXRvaShhcmd2WzNdKSwgTiA9IGF0b2koYXJndls0XSksIEsgPSBhdG9pKGFyZ3ZbNV0pOwogICAgaW50IHJlcHMgPSBhdG9pKGFyZ3ZbNl0pLCBwdXNoID0gYXRvaShhcmd2WzddKTsKICAgIGNvbnN0IGNoYXIgKmR1bXAgPSBhcmd2WzhdOwogICAgaW50IGNvbWJpbmUgPSBhcmdjID4gOSA/IGF0b2koYXJndls5XSkgOiAwOwogICAgaW50IG1pc2FsaWduID0gYXJnYyA+IDEwID8gYXRvaShhcmd2WzEwXSkgOiAwOwogICAgaW50IHJlcXN1YiA9IGFyZ2MgPiAxMSA/IGF0b2koYXJndlsxMV0pIDogMDsKICAgIGNvbnN0IGNoYXIgKmV4dHNbMV07IGludCBuZXh0cyA9IDA7IHZvaWQgKnBuZXh0ID0gTlVMTDsKICAgIFZrUGh5c2ljYWxEZXZpY2VTdWJncm91cFNpemVDb250cm9sRmVhdHVyZXMgc3NjZiA9IHsKICAgICAgICAuc1R5cGUgPSBWS19TVFJVQ1RVUkVfVFlQRV9QSFlTSUNBTF9ERVZJQ0VfU1VCR1JPVVBfU0laRV9DT05UUk9MX0ZFQVRVUkVTLAogICAgICAgIC5zdWJncm91cFNpemVDb250cm9sID0gVktfVFJVRSwgLmNvbXB1dGVGdWxsU3ViZ3JvdXBzID0gVktfVFJVRSB9OwogICAgaWYgKHJlcXN1YikgeyBleHRzWzBdID0gIlZLX0VYVF9zdWJncm91cF9zaXplX2NvbnRyb2wiOyBuZXh0cyA9IDE7IHBuZXh0ID0gJnNzY2Y7IH0KICAgIEN0eCBjID0gbWtjdHgoZXh0cywgbmV4dHMsIHBuZXh0KTsKICAgIFZrUGh5c2ljYWxEZXZpY2VQcm9wZXJ0aWVzIHByOyB2a0dldFBoeXNpY2FsRGV2aWNlUHJvcGVydGllcyhjLnBoeXMsICZwcik7CiAgICBwcmludGYoIkxJTUlUUyBtaW5TdG9yYWdlQnVmZmVyT2Zmc2V0QWxpZ25tZW50PSVsbHUgbWF4UHVzaENvbnN0YW50c1NpemU9JXVcbiIsCiAgICAgICAgICAgKHVuc2lnbmVkIGxvbmcgbG9uZylwci5saW1pdHMubWluU3RvcmFnZUJ1ZmZlck9mZnNldEFsaWdubWVudCwKICAgICAgICAgICBwci5saW1pdHMubWF4UHVzaENvbnN0YW50c1NpemUpOwogICAgaW50IG5iID0gcHVzaCA/IDQgOiA1OwogICAgVmtEZXZpY2VTaXplIHN6c1s1XSA9IHsgKFZrRGV2aWNlU2l6ZSlNICogSyAvIDQgKiA0ICsgNCwgKFZrRGV2aWNlU2l6ZSlLICogTiAvIDQgKiA0ICsgNCwKICAgICAgICAyNTYgKiA0LCAoVmtEZXZpY2VTaXplKU0gKiBOICogNCwgMjAgfTsKICAgIHN6c1swXSA9ICgoVmtEZXZpY2VTaXplKU0gKiBLICsgMykgLyA0ICogNDsKICAgIHN6c1sxXSA9ICgoVmtEZXZpY2VTaXplKUsgKiBOICsgMykgLyA0ICogNDsKICAgIEJ1ZiBidWZzWzVdOwogICAgVmtEZXZpY2VNZW1vcnkgY29tYm1lbSA9IFZLX05VTExfSEFORExFOyBjaGFyICpjb21icHRyID0gTlVMTDsKICAgIGlmIChjb21iaW5lKSB7CiAgICAgICAgVmtEZXZpY2VTaXplIGFsaWduID0gcHIubGltaXRzLm1pblN0b3JhZ2VCdWZmZXJPZmZzZXRBbGlnbm1lbnQ7CiAgICAgICAgVmtEZXZpY2VTaXplIHRvdCA9IDA7IFZrRGV2aWNlU2l6ZSBvZmZzWzVdOwogICAgICAgIGZvciAoaW50IGkgPSAwOyBpIDwgbmI7IGkrKykgeyBvZmZzW2ldID0gdG90OyB0b3QgKz0gKHN6c1tpXSArIGFsaWduIC0gMSkgLyBhbGlnbiAqIGFsaWduOyB9CiAgICAgICAgLyogb25lIGJ1ZmZlciBvYmplY3QgcGVyIGJpbmRpbmcsIGFsbCBib3VuZCBpbnRvIE9ORSBhbGxvY2F0aW9uICovCiAgICAgICAgVmtCdWZmZXJDcmVhdGVJbmZvIGJpID0geyAuc1R5cGUgPSBWS19TVFJVQ1RVUkVfVFlQRV9CVUZGRVJfQ1JFQVRFX0lORk8sIC5zaXplID0gdG90LAogICAgICAgICAgICAudXNhZ2UgPSBWS19CVUZGRVJfVVNBR0VfU1RPUkFHRV9CVUZGRVJfQklULCAuc2hhcmluZ01vZGUgPSBWS19TSEFSSU5HX01PREVfRVhDTFVTSVZFIH07CiAgICAgICAgVmtCdWZmZXIgYmlnOyBDSyh2a0NyZWF0ZUJ1ZmZlcihjLmRldiwgJmJpLCBOVUxMLCAmYmlnKSk7CiAgICAgICAgVmtNZW1vcnlSZXF1aXJlbWVudHMgbXI7IHZrR2V0QnVmZmVyTWVtb3J5UmVxdWlyZW1lbnRzKGMuZGV2LCBiaWcsICZtcik7CiAgICAgICAgVmtNZW1vcnlBbGxvY2F0ZUluZm8gYWkgPSB7IC5zVHlwZSA9IFZLX1NUUlVDVFVSRV9UWVBFX01FTU9SWV9BTExPQ0FURV9JTkZPLAogICAgICAgICAgICAuYWxsb2NhdGlvblNpemUgPSBtci5zaXplLCAubWVtb3J5VHlwZUluZGV4ID0gZmluZF9tZW0oYy5waHlzLCBtci5tZW1vcnlUeXBlQml0cywKICAgICAgICAgICAgICAgIFZLX01FTU9SWV9QUk9QRVJUWV9IT1NUX1ZJU0lCTEVfQklUIHwgVktfTUVNT1JZX1BST1BFUlRZX0hPU1RfQ09IRVJFTlRfQklUKSB9OwogICAgICAgIENLKHZrQWxsb2NhdGVNZW1vcnkoYy5kZXYsICZhaSwgTlVMTCwgJmNvbWJtZW0pKTsKICAgICAgICBDSyh2a0JpbmRCdWZmZXJNZW1vcnkoYy5kZXYsIGJpZywgY29tYm1lbSwgMCkpOwogICAgICAgIENLKHZrTWFwTWVtb3J5KGMuZGV2LCBjb21ibWVtLCAwLCB0b3QsIDAsICh2b2lkICoqKSZjb21icHRyKSk7CiAgICAgICAgbWVtc2V0KGNvbWJwdHIsIDAsIHRvdCk7CiAgICAgICAgZm9yIChpbnQgaSA9IDA7IGkgPCBuYjsgaSsrKSB7IGJ1ZnNbaV0uYnVmID0gYmlnOyBidWZzW2ldLm1lbSA9IGNvbWJtZW07CiAgICAgICAgICAgIGJ1ZnNbaV0ub2ZmID0gb2Zmc1tpXTsgYnVmc1tpXS5zaXplID0gc3pzW2ldOwogICAgICAgICAgICBidWZzW2ldLnB0ciA9IGNvbWJwdHIgKyBvZmZzW2ldOyB9CiAgICAgICAgaWYgKG1pc2FsaWduKSBidWZzWzFdLm9mZiArPSBtaXNhbGlnbjsKICAgICAgICBwcmludGYoIkNPTUJJTkUgb2Zmc2V0cyBvayAoYWxpZ24gJWxsdSksIG1pc2FsaWduPSVkXG4iLAogICAgICAgICAgICAgICAodW5zaWduZWQgbG9uZyBsb25nKWFsaWduLCBtaXNhbGlnbik7CiAgICB9IGVsc2UgewogICAgICAgIGZvciAoaW50IGkgPSAwOyBpIDwgbmI7IGkrKykgYnVmc1tpXSA9IG1rYnVmKCZjLCBzenNbaV0pOwogICAgfQogICAgLyogZmlsbCBjb2RlcyBkZXRlcm1pbmlzdGljYWxseSAqLwogICAgdWludDMyX3Qgc3QgPSAxMjM0NTsKICAgIGZvciAoaW50IGkgPSAwOyBpIDwgMjsgaSsrKSB7CiAgICAgICAgdWludDhfdCAqcCA9IGJ1ZnNbaV0ucHRyOwogICAgICAgIFZrRGV2aWNlU2l6ZSBieXRlcyA9IChpID09IDAgPyAoVmtEZXZpY2VTaXplKU0gKiBLIDogKFZrRGV2aWNlU2l6ZSlLICogTik7CiAgICAgICAgZm9yIChWa0RldmljZVNpemUgaiA9IDA7IGogPCBieXRlczsgaisrKSB7CiAgICAgICAgICAgIHN0ID0gc3QgKiAxNjY0NTI1dSArIDEwMTM5MDQyMjN1OwogICAgICAgICAgICBwW2pdID0gKHVpbnQ4X3QpKChzdCA+PiAyNCkgJiAweDdGKTsgLyogZmluaXRlIGNvZGVzIG9ubHkgKi8KICAgICAgICB9CiAgICB9CiAgICBmbG9hdCAqbHV0ID0gYnVmc1syXS5wdHI7CiAgICBmb3IgKGludCBpID0gMDsgaSA8IDI1NjsgaSsrKSBsdXRbaV0gPSBlNG0zZm5fZGVjb2RlKGkpOwogICAgc3RydWN0IHsgdWludDMyX3QgTSwgTiwgSzsgZmxvYXQgc0EsIHNCOyB9IHBhcmFtcyA9IHsgTSwgTiwgSywgMC4wMTNmLCAwLjAxN2YgfTsKICAgIGlmICghcHVzaCkgbWVtY3B5KGJ1ZnNbNF0ucHRyLCAmcGFyYW1zLCAyMCk7CiAgICBWa0Rlc2NyaXB0b3JTZXRMYXlvdXQgZHNsID0gbWtsYXlvdXQoJmMsIG5iLCBwdXNoKTsKICAgIFZrUGlwZWxpbmVMYXlvdXQgbGF5ID0gbWtsYXkoJmMsIGRzbCwgcHVzaCwgMjApOwogICAgVmtEZXNjcmlwdG9yU2V0IGRzID0gbWtzZXQoJmMsIGRzbCwgYnVmcywgbmIpOwogICAgZG91YmxlIHQwID0gbm93X21zKCk7CiAgICBWa1BpcGVsaW5lIHBpcGUgPSBta3BpcGUoJmMsIHNwdiwgbGF5LCBOVUxMLCByZXFzdWIpOwogICAgcHJpbnRmKCJQSVBFQ1JFQVRFIG1zICUuM2ZcbiIsIG5vd19tcygpIC0gdDApOwogICAgLyogZGlzcGF0Y2ggZ2VvbWV0cnk6IGRlZmF1bHQgMTZ4MTYgdGlsZXMgb3ZlciAoTixNKTsgc2hhZGVycyB3aXRoCiAgICAgICAyeDIgcmVnaXN0ZXIgdGlsZXMgYXJlIGNvbXBpbGVkIGZvciBoYWxmIGV4dGVudHMgLSB0aGUgcHl0aG9uCiAgICAgICBkcml2ZXIgcGFzc2VzIGdlb21ldHJ5IHRocm91Z2ggZW52IEdFTU1fR1gvR1kgZGl2aXNvcnMgKi8KICAgIGludCBkdnggPSBnZXRlbnYoIkdFTU1fRFZYIikgPyBhdG9pKGdldGVudigiR0VNTV9EVlgiKSkgOiAxOwogICAgaW50IGR2eSA9IGdldGVudigiR0VNTV9EVlkiKSA/IGF0b2koZ2V0ZW52KCJHRU1NX0RWWSIpKSA6IDE7CiAgICBpbnQgbHggPSBnZXRlbnYoIkdFTU1fTFgiKSA/IGF0b2koZ2V0ZW52KCJHRU1NX0xYIikpIDogMTY7CiAgICBpbnQgbHkgPSBnZXRlbnYoIkdFTU1fTFkiKSA/IGF0b2koZ2V0ZW52KCJHRU1NX0xZIikpIDogMTY7CiAgICB1aW50MzJfdCBneCA9IChOIC8gZHZ4ICsgbHggLSAxKSAvIGx4LCBneSA9IChNIC8gZHZ5ICsgbHkgLSAxKSAvIGx5OwogICAgZm9yIChpbnQgaSA9IDA7IGkgPCAzOyBpKyspCiAgICAgICAgZGlzcGF0Y2goJmMsIHBpcGUsIGxheSwgZHMsIGd4LCBneSwgcHVzaCA/ICZwYXJhbXMgOiBOVUxMLCAyMCk7CiAgICBwcmludGYoIldBUk0gZG9uZVxuIik7CiAgICBmb3IgKGludCBpID0gMDsgaSA8IHJlcHM7IGkrKykgewogICAgICAgIGRvdWJsZSBkdCA9IGRpc3BhdGNoKCZjLCBwaXBlLCBsYXksIGRzLCBneCwgZ3ksIHB1c2ggPyAmcGFyYW1zIDogTlVMTCwgMjApOwogICAgICAgIHByaW50ZigiRElTUCAlLjRmXG4iLCBkdCk7CiAgICB9CiAgICBpZiAoc3RyY21wKGR1bXAsICItIikgIT0gMCkgewogICAgICAgIEZJTEUgKmYgPSBmb3BlbihkdW1wLCAid2IiKTsKICAgICAgICBmd3JpdGUoYnVmc1szXS5wdHIsIDQsIChzaXplX3QpTSAqIE4sIGYpOyBmY2xvc2UoZik7CiAgICAgICAgcHJpbnRmKCJEVU1QRUQgJXNcbiIsIGR1bXApOwogICAgfQogICAgcHJpbnRmKCJHRU1NRE9ORVxuIik7CiAgICByZXR1cm4gMDsKfQoKc3RhdGljIGludCBtb2RlX2NvbnZlcnQoaW50IGFyZ2MsIGNoYXIgKiphcmd2KSB7CiAgICAvKiBjb252ZXJ0IHNwdiBpbi5iaW4gb3V0LmJpbiAqLwogICAgY29uc3QgY2hhciAqc3B2ID0gYXJndlsyXTsKICAgIEZJTEUgKmYgPSBmb3Blbihhcmd2WzNdLCAicmIiKTsgZnNlZWsoZiwgMCwgU0VFS19FTkQpOwogICAgbG9uZyBuYnl0ZXMgPSBmdGVsbChmKTsgZnNlZWsoZiwgMCwgU0VFS19TRVQpOwogICAgaW50IG4gPSBuYnl0ZXMgLyA0OwogICAgZmxvYXQgKnhzID0gbWFsbG9jKG5ieXRlcyk7CiAgICBpZiAoZnJlYWQoeHMsIDEsIG5ieXRlcywgZikgIT0gKHNpemVfdCluYnl0ZXMpIHJldHVybiAyOwogICAgZmNsb3NlKGYpOwogICAgQ3R4IGMgPSBta2N0eChOVUxMLCAwLCBOVUxMKTsKICAgIEJ1ZiBieCA9IG1rYnVmKCZjLCBuICogNCksIGJsID0gbWtidWYoJmMsIDI1NiAqIDQpLCBibHAgPSBta2J1ZigmYywgMTI4ICogNCk7CiAgICBCdWYgYmNvZGVzID0gbWtidWYoJmMsICgobiArIDMpIC8gNCkgKiA0KSwgYnJ0ID0gbWtidWYoJmMsIG4gKiA0KSwKICAgICAgICBiYWUgPSBta2J1ZigmYywgbiAqIDQpLCBicCA9IG1rYnVmKCZjLCA0KTsKICAgIG1lbWNweShieC5wdHIsIHhzLCBuICogNCk7CiAgICBmbG9hdCAqbHV0ID0gYmwucHRyLCAqbHAgPSBibHAucHRyOwogICAgZm9yIChpbnQgaSA9IDA7IGkgPCAyNTY7IGkrKykgbHV0W2ldID0gZTRtM2ZuX2RlY29kZShpKTsKICAgIGZvciAoaW50IGkgPSAwOyBpIDwgMTI4OyBpKyspIHsgZmxvYXQgdiA9IGU0bTNmbl9kZWNvZGUoaSk7IGxwW2ldID0gaXNuYW4odikgPyA0NDguMGYgOiB2OyB9CiAgICAqKHVpbnQzMl90ICopYnAucHRyID0gbjsKICAgIEJ1ZiBhbGxbN10gPSB7IGJ4LCBibCwgYmxwLCBiY29kZXMsIGJydCwgYmFlLCBicCB9OwogICAgVmtEZXNjcmlwdG9yU2V0TGF5b3V0IGRzbCA9IG1rbGF5b3V0KCZjLCA3LCAwKTsKICAgIFZrUGlwZWxpbmVMYXlvdXQgbGF5ID0gbWtsYXkoJmMsIGRzbCwgMCwgMCk7CiAgICBWa0Rlc2NyaXB0b3JTZXQgZHMgPSBta3NldCgmYywgZHNsLCBhbGwsIDcpOwogICAgVmtQaXBlbGluZSBwaXBlID0gbWtwaXBlKCZjLCBzcHYsIGxheSwgTlVMTCwgMCk7CiAgICBkaXNwYXRjaCgmYywgcGlwZSwgbGF5LCBkcywgKG4gKyAyNTUpIC8gMjU2LCAxLCBOVUxMLCAwKTsKICAgIEZJTEUgKm8gPSBmb3Blbihhcmd2WzRdLCAid2IiKTsKICAgIGZ3cml0ZShiY29kZXMucHRyLCAxLCAoKG4gKyAzKSAvIDQpICogNCwgbyk7CiAgICBmd3JpdGUoYnJ0LnB0ciwgNCwgbiwgbyk7CiAgICBmd3JpdGUoYmFlLnB0ciwgNCwgbiwgbyk7CiAgICBmY2xvc2Uobyk7CiAgICBwcmludGYoIkNPTlZFUlRET05FIG49JWRcbiIsIG4pOwogICAgcmV0dXJuIDA7Cn0KCnN0YXRpYyBpbnQgbW9kZV9jb2xkKGludCBhcmdjLCBjaGFyICoqYXJndikgewogICAgLyogY29sZCBzcHYgY2FjaGVmaWxlfC0gcHJld2FybSAqLwogICAgY29uc3QgY2hhciAqc3B2ID0gYXJndlsyXSwgKmNhY2hlcGF0aCA9IGFyZ3ZbM107CiAgICBpbnQgcHJld2FybSA9IGF0b2koYXJndls0XSk7CiAgICBkb3VibGUgdEEgPSBub3dfbXMoKTsKICAgIEN0eCBjID0gbWtjdHgoTlVMTCwgMCwgTlVMTCk7CiAgICBwcmludGYoIkNUWCBtcyAlLjNmXG4iLCBub3dfbXMoKSAtIHRBKTsKICAgIGludCBNID0gMjU2LCBOID0gMjU2LCBLID0gMjU2OwogICAgQnVmIGJ1ZnNbNV07CiAgICBWa0RldmljZVNpemUgc3pzWzVdID0geyAoKFZrRGV2aWNlU2l6ZSlNICogSyArIDMpIC8gNCAqIDQsICgoVmtEZXZpY2VTaXplKUsgKiBOICsgMykgLyA0ICogNCwKICAgICAgICAyNTYgKiA0LCAoVmtEZXZpY2VTaXplKU0gKiBOICogNCwgMjAgfTsKICAgIGZvciAoaW50IGkgPSAwOyBpIDwgNTsgaSsrKSBidWZzW2ldID0gbWtidWYoJmMsIHN6c1tpXSk7CiAgICBmbG9hdCAqbHV0ID0gYnVmc1syXS5wdHI7CiAgICBmb3IgKGludCBpID0gMDsgaSA8IDI1NjsgaSsrKSBsdXRbaV0gPSBlNG0zZm5fZGVjb2RlKGkpOwogICAgc3RydWN0IHsgdWludDMyX3QgTSwgTiwgSzsgZmxvYXQgc0EsIHNCOyB9IHBhcmFtcyA9IHsgTSwgTiwgSywgMC4wMWYsIDAuMDFmIH07CiAgICBtZW1jcHkoYnVmc1s0XS5wdHIsICZwYXJhbXMsIDIwKTsKICAgIFZrRGVzY3JpcHRvclNldExheW91dCBkc2wgPSBta2xheW91dCgmYywgNSwgMCk7CiAgICBWa1BpcGVsaW5lTGF5b3V0IGxheSA9IG1rbGF5KCZjLCBkc2wsIDAsIDApOwogICAgVmtEZXNjcmlwdG9yU2V0IGRzID0gbWtzZXQoJmMsIGRzbCwgYnVmcywgNSk7CiAgICBWa1BpcGVsaW5lQ2FjaGUgY2FjaGUgPSBWS19OVUxMX0hBTkRMRTsKICAgIHNpemVfdCBjc3ogPSAwOyB2b2lkICpjZGF0YSA9IE5VTEw7CiAgICBpbnQgaGF2ZV9jYWNoZSA9IDA7CiAgICBpZiAoc3RyY21wKGNhY2hlcGF0aCwgIi0iKSAhPSAwKSB7CiAgICAgICAgRklMRSAqZiA9IGZvcGVuKGNhY2hlcGF0aCwgInJiIik7CiAgICAgICAgaWYgKGYpIHsgZnNlZWsoZiwgMCwgU0VFS19FTkQpOyBjc3ogPSBmdGVsbChmKTsgZnNlZWsoZiwgMCwgU0VFS19TRVQpOwogICAgICAgICAgICBjZGF0YSA9IG1hbGxvYyhjc3opOyBpZiAoZnJlYWQoY2RhdGEsIDEsIGNzeiwgZikgIT0gY3N6KSByZXR1cm4gMjsKICAgICAgICAgICAgZmNsb3NlKGYpOyBoYXZlX2NhY2hlID0gMTsgfQogICAgfQogICAgVmtQaXBlbGluZUNhY2hlQ3JlYXRlSW5mbyBjY2kgPSB7IC5zVHlwZSA9IFZLX1NUUlVDVFVSRV9UWVBFX1BJUEVMSU5FX0NBQ0hFX0NSRUFURV9JTkZPLAogICAgICAgIC5pbml0aWFsRGF0YVNpemUgPSBjc3osIC5wSW5pdGlhbERhdGEgPSBjZGF0YSB9OwogICAgQ0sodmtDcmVhdGVQaXBlbGluZUNhY2hlKGMuZGV2LCAmY2NpLCBOVUxMLCAmY2FjaGUpKTsKICAgIHByaW50ZigiQ0FDSEUgbG9hZGVkPSVkIGJ5dGVzPSV6dVxuIiwgaGF2ZV9jYWNoZSwgY3N6KTsKICAgIGlmIChwcmV3YXJtKSB7CiAgICAgICAgLyogYSBkaWZmZXJlbnQsIHRyaXZpYWwgcGlwZWxpbmUncyBmaXJzdCBkaXNwYXRjaCB3YXJtcyB0aGUgR1BVICovCiAgICAgICAgVmtQaXBlbGluZSB3YXJtID0gbWtwaXBlKCZjLCAidHJpdmlhbC5zcHYiLCBsYXksIGNhY2hlLCAwKTsKICAgICAgICBkb3VibGUgdHcgPSBkaXNwYXRjaCgmYywgd2FybSwgbGF5LCBkcywgMSwgMSwgTlVMTCwgMCk7CiAgICAgICAgcHJpbnRmKCJQUkVXQVJNIGRpc3AgbXMgJS40ZlxuIiwgdHcpOwogICAgfQogICAgZG91YmxlIHQwID0gbm93X21zKCk7CiAgICBWa1BpcGVsaW5lIHBpcGUgPSBta3BpcGUoJmMsIHNwdiwgbGF5LCBjYWNoZSwgMCk7CiAgICBwcmludGYoIlBJUEVDUkVBVEUgbXMgJS4zZlxuIiwgbm93X21zKCkgLSB0MCk7CiAgICBpZiAoc3RyY21wKGNhY2hlcGF0aCwgIi0iKSAhPSAwKSB7CiAgICAgICAgc2l6ZV90IG91dCA9IDA7IENLKHZrR2V0UGlwZWxpbmVDYWNoZURhdGEoYy5kZXYsIGNhY2hlLCAmb3V0LCBOVUxMKSk7CiAgICAgICAgdm9pZCAqYnVmID0gbWFsbG9jKG91dCk7IENLKHZrR2V0UGlwZWxpbmVDYWNoZURhdGEoYy5kZXYsIGNhY2hlLCAmb3V0LCBidWYpKTsKICAgICAgICBGSUxFICpmID0gZm9wZW4oY2FjaGVwYXRoLCAid2IiKTsgZndyaXRlKGJ1ZiwgMSwgb3V0LCBmKTsgZmNsb3NlKGYpOwogICAgICAgIHByaW50ZigiQ0FDSEUgc2F2ZWQgYnl0ZXM9JXp1XG4iLCBvdXQpOwogICAgfQogICAgZG91YmxlIGQxID0gZGlzcGF0Y2goJmMsIHBpcGUsIGxheSwgZHMsIDE2LCAxNiwgTlVMTCwgMCk7CiAgICBkb3VibGUgZDIgPSBkaXNwYXRjaCgmYywgcGlwZSwgbGF5LCBkcywgMTYsIDE2LCBOVUxMLCAwKTsKICAgIHByaW50ZigiRklSU1QgbXMgJS40ZiBTRUNPTkQgbXMgJS40ZlxuIiwgZDEsIGQyKTsKICAgIGRvdWJsZSB0c1syMF07CiAgICBmb3IgKGludCBpID0gMDsgaSA8IDIwOyBpKyspIHRzW2ldID0gZGlzcGF0Y2goJmMsIHBpcGUsIGxheSwgZHMsIDE2LCAxNiwgTlVMTCwgMCk7CiAgICBmb3IgKGludCBpID0gMDsgaSA8IDIwOyBpKyspIGZvciAoaW50IGogPSBpICsgMTsgaiA8IDIwOyBqKyspCiAgICAgICAgaWYgKHRzW2pdIDwgdHNbaV0pIHsgZG91YmxlIHQgPSB0c1tpXTsgdHNbaV0gPSB0c1tqXTsgdHNbal0gPSB0OyB9CiAgICBwcmludGYoIlNURUFEWSBtcyAlLjRmXG4iLCB0c1sxMF0pOwogICAgcHJpbnRmKCJDT0xERE9ORVxuIik7CiAgICByZXR1cm4gMDsKfQoKaW50IG1haW4oaW50IGFyZ2MsIGNoYXIgKiphcmd2KSB7CiAgICBpZiAoYXJnYyA8IDIpIHsgZnByaW50ZihzdGRlcnIsICJtb2RlIHJlcXVpcmVkXG4iKTsgcmV0dXJuIDI7IH0KICAgIGlmICghc3RyY21wKGFyZ3ZbMV0sICJnZW1tIikpIHJldHVybiBtb2RlX2dlbW0oYXJnYywgYXJndik7CiAgICBpZiAoIXN0cmNtcChhcmd2WzFdLCAiY29udmVydCIpKSByZXR1cm4gbW9kZV9jb252ZXJ0KGFyZ2MsIGFyZ3YpOwogICAgaWYgKCFzdHJjbXAoYXJndlsxXSwgImNvbGQiKSkgcmV0dXJuIG1vZGVfY29sZChhcmdjLCBhcmd2KTsKICAgIGZwcmludGYoc3RkZXJyLCAidW5rbm93biBtb2RlXG4iKTsKICAgIHJldHVybiAyOwp9Cg=="))
rc, out = sh("gcc -O2 -Wall -o vk_lab vk_lab.c -lvulkan -lm 2>&1 | head -20; "
             "gcc -O2 -Wall -o vk_host vk_host.c -lvulkan -lm 2>&1 | head -5")
res['build_rc'] = rc
beat(f"hosts built rc={rc}: {out[-200:]}")

HDR = """#version 450
#extension GL_GOOGLE_include_directive : enable
layout(local_size_x = %d, local_size_y = %d) in;
layout(std430, binding = 0) readonly buffer A { uint a[]; };
layout(std430, binding = 1) readonly buffer B { uint b[]; };
layout(std430, binding = 2) readonly buffer L { float lut[256]; };
layout(std430, binding = 3) writeonly buffer C { float c[]; };
layout(std430, binding = 4) readonly buffer P { uint M, N, K; float sA, sB; };
#include "fp8_common.glsl"
"""
BODY = """
void main() {
    uint col = gl_GlobalInvocationID.x;
    uint row = gl_GlobalInvocationID.y;
    if (row >= M || col >= N) return;
    float acc = 0.0;
    uint wordsA = %s, wordsB = %s;
    for (uint k = 0u; k < K; k++) {
        uint ca = unpack_code(a[%s], k %% 4u);
        uint cb = unpack_code(b[%s], %s);
        acc += %s;
    }
    c[row * N + col] = acc * sA * sB;
}
"""
DEC = "fp8_decode(ca, lut) * fp8_decode(cb, lut)"
def gemm_src(lx, ly, aread, bread, bidx, acc=DEC):
    return (HDR % (lx, ly)) + (BODY % (aread[0], bread[0], aread[1], bread[1], bidx, acc))
ORIENT = {
    'nn': gemm_src(16, 16, ("(K + 3u) / 4u", "row * wordsA + k / 4u"),
                   ("(N + 3u) / 4u", "k * wordsB + col / 4u"), "col % 4u"),
    'nt': gemm_src(16, 16, ("(K + 3u) / 4u", "row * wordsA + k / 4u"),
                   ("(K + 3u) / 4u", "col * wordsB + k / 4u"), "k % 4u"),
    'tn': gemm_src(16, 16, ("(M + 3u) / 4u", "k * wordsA + row / 4u"),
                   ("(N + 3u) / 4u", "k * wordsB + col / 4u"), "col % 4u"),
    'tt': gemm_src(16, 16, ("(M + 3u) / 4u", "k * wordsA + row / 4u"),
                   ("(K + 3u) / 4u", "col * wordsB + k / 4u"), "k % 4u"),
}
# TN/TT read A by row index inside unpack: index expr must use row%4 for A.
ORIENT['tn'] = ORIENT['tn'].replace("unpack_code(a[k * wordsA + row / 4u], k % 4u)",
                                   "unpack_code(a[k * wordsA + row / 4u], row % 4u)")
ORIENT['tt'] = ORIENT['tt'].replace("unpack_code(a[k * wordsA + row / 4u], k % 4u)",
                                   "unpack_code(a[k * wordsA + row / 4u], row % 4u)")
PUSH_HDR = """#version 450
#extension GL_GOOGLE_include_directive : enable
layout(local_size_x = 16, local_size_y = 16) in;
layout(std430, binding = 0) readonly buffer A { uint a[]; };
layout(std430, binding = 1) readonly buffer B { uint b[]; };
layout(std430, binding = 2) readonly buffer L { float lut[256]; };
layout(std430, binding = 3) writeonly buffer C { float c[]; };
layout(push_constant) uniform P { uint M, N, K; float sA, sB; };
#include "fp8_common.glsl"
"""
ORIENT['push'] = PUSH_HDR + (BODY % ("(K + 3u) / 4u", "(N + 3u) / 4u",
                             "row * wordsA + k / 4u", "k * wordsB + col / 4u",
                             "col % 4u", DEC))
F16_ACC = "float(fp8_decode(ca, lut)) * float(fp8_decode(cb, lut))"
F16T = (HDR % (16, 16)).replace('#include "fp8_common.glsl"',
        '#extension GL_EXT_shader_explicit_arithmetic_types_float16 : enable\n'
        '#include "fp8_common.glsl"') + \
    (BODY % ("(K + 3u) / 4u", "(N + 3u) / 4u", "row * wordsA + k / 4u",
             "k * wordsB + col / 4u", "col % 4u",
             "float(float16_t(fp8_decode(ca, lut)) * float16_t(fp8_decode(cb, lut)))"))
ORIENT['f16'] = F16T
BF16T = (HDR % (16, 16)).replace('#include "fp8_common.glsl"',
        '#extension GL_KHR_shader_bfloat16 : enable\n'
        '#include "fp8_common.glsl"') + \
    (BODY % ("(K + 3u) / 4u", "(N + 3u) / 4u", "row * wordsA + k / 4u",
             "k * wordsB + col / 4u", "col % 4u",
             "float(bfloat16_t(fp8_decode(ca, lut)) * bfloat16_t(fp8_decode(cb, lut)))"))
ORIENT['bf16'] = BF16T
RT = (HDR % (16, 16)) + """
void main() {
    uint col = gl_GlobalInvocationID.x * 2u;
    uint row = gl_GlobalInvocationID.y * 2u;
    uint wordsA = (K + 3u) / 4u, wordsB = (N + 3u) / 4u;
    for (uint dr = 0u; dr < 2u; dr++) for (uint dc = 0u; dc < 2u; dc++) {
        uint r = row + dr, co = col + dc;
        if (r >= M || co >= N) continue;
        float acc = 0.0;
        for (uint k = 0u; k < K; k++) {
            uint ca = unpack_code(a[r * wordsA + k / 4u], k % 4u);
            uint cb = unpack_code(b[k * wordsB + co / 4u], co % 4u);
            acc += fp8_decode(ca, lut) * fp8_decode(cb, lut);
        }
        c[r * N + co] = acc * sA * sB;
    }
}
"""
ORIENT['rt2'] = RT
for nm, src in ORIENT.items():
    open(os.path.join(WORK, f'gemm_{nm}.comp'), 'w').write(src)
for lx, ly in ((8, 8), (32, 8), (16, 32)):
    open(os.path.join(WORK, f'gemm_t{lx}x{ly}.comp'), 'w').write(
        gemm_src(lx, ly, ("(K + 3u) / 4u", "row * wordsA + k / 4u"),
                 ("(N + 3u) / 4u", "k * wordsB + col / 4u"), "col % 4u"))
open(os.path.join(WORK, 'trivial.comp'), 'w').write(
    "#version 450\nlayout(local_size_x = 64) in;\nvoid main() { }\n")
comp = {}
allsh = ['fp8_gemm', 'fp8_convert', 'fp8_accum', 'trivial'] + \
        [f'gemm_{nm}' for nm in ORIENT] + ['gemm_t8x8', 'gemm_t32x8', 'gemm_t16x32']
for s in allsh:
    rc, out = sh(f"glslangValidator -V {s}.comp -I. -o {s}.spv 2>&1")
    comp[s] = (rc == 0 and os.path.exists(os.path.join(WORK, s + '.spv')))
    if not comp[s]:
        res.setdefault('shader_compile_fail', {})[s] = out[-300:]
res['shader_compile'] = comp
beat(f"shaders compiled: {sum(comp.values())}/{len(comp)} "
     f"(bf16: {comp.get('gemm_bf16')})")

beat("stock harness sanity")
rc, out = sh("./vk_host 0", timeout=300)
res['vk_host_pass'] = 'HOST PASS' in out
beat(f"vk_host HOST PASS: {res['vk_host_pass']}")

def run_gemm(spv, M, N, K, reps, push=0, combine=0, misalign=0, reqsub=0,
             env=None, timeout=600, dump='-'):
    cmd = (f"./vk_lab gemm {spv} {M} {N} {K} {reps} {push} {dump} "
           f"{combine} {misalign} {reqsub}")
    rc, out = sh(cmd, timeout=timeout, env=env)
    m, ds = med_disp(out)
    lim = re.search(r"LIMITS .*", out)
    return rc, out, m, ds, (lim.group(0) if lim else None)

# ---------- #354 denormals ----------
beat("#354 denormal test set")
import torch
import s3quant
sub = [m * 2.0 ** -9 for m in range(0, 9)]                    # subnormal grid
mid = [(m + 0.5) * 2.0 ** -9 for m in range(0, 8)]            # midpoints
probes354 = sorted(set(sub + mid + [2.0 ** -10, 2.0 ** -11, 3 * 2.0 ** -11,
                                    2.0 ** -6, 2.0 ** -7, 1e-30, 1e-40, 1e-45,
                                    0.0, 1.0, -2.0 ** -9, -3 * 2.0 ** -10]))
probes354 = np.array(probes354, dtype=np.float32)
probes354.tofile(os.path.join(WORK, 'p354.bin'))
rc, out = sh(f"./vk_lab convert fp8_convert.spv p354.bin o354.bin", timeout=300)
n = len(probes354)
raw = open(os.path.join(WORK, 'o354.bin'), 'rb').read()
codes_vk = np.frombuffer(raw[:((n + 3) // 4) * 4], dtype=np.uint8)[:n]
rt_vk = np.frombuffer(raw[((n + 3) // 4) * 4: ((n + 3) // 4) * 4 + n * 4],
                      dtype=np.float32)
def torch_codes(vals, dev):
    pv = torch.tensor(vals, dtype=torch.float32, device=dev)
    return [int(cc) for cc in pv.to(torch.float8_e4m3fn).view(torch.uint8).cpu().tolist()]
_defc, _defd, _defk = s3quant.encode_vec('E4M3FN', probes354.astype(np.float64))
res['i354'] = {
    'probes': [float(v) for v in probes354],
    'vulkan_codes': [int(cc) for cc in codes_vk],
    'definition_codes': [int(cc) for cc in _defc],
    'torch_gpu_codes': torch_codes(probes354, 'cuda'),
    'torch_cpu_codes': torch_codes(probes354, 'cpu'),
    'vulkan_roundtrip': [float(v) for v in rt_vk],
    'vulkan_vs_definition_mismatch': int(np.sum(codes_vk != _defc)),
    'torch_gpu_vs_definition_mismatch': int(np.sum(
        np.array(torch_codes(probes354, 'cuda')) != _defc)),
}
beat(f"#354: vk vs def mismatches {res['i354']['vulkan_vs_definition_mismatch']}, "
     f"torch-gpu vs def {res['i354']['torch_gpu_vs_definition_mismatch']}")

# ---------- #1916 lane identity ----------
beat("#1916 lane identity sweep")
rng = np.random.default_rng(11)
mags = np.array(sorted(set(abs(v) for v in
                    [s3quant.decode_vec('E4M3FN', np.array([cc]))[0]
                     for cc in range(128)] if np.isfinite(v))))
mids = (mags[:-1] + mags[1:]) / 2
probe1916 = np.concatenate([
    mags, mids, -mags[1:], -mids,
    rng.standard_normal(20000).astype(np.float32) * 0.05,
    rng.standard_normal(5000).astype(np.float32) * 3.0,
    np.array([0.0, -0.0, 448.0, 464.0, 464.1, 500.0, 65520.0,
              float('inf'), -float('inf'), float('nan')], dtype=np.float32),
]).astype(np.float32)
probe1916.tofile(os.path.join(WORK, 'p1916.bin'))
rc, out = sh(f"./vk_lab convert fp8_convert.spv p1916.bin o1916.bin", timeout=600)
n = len(probe1916)
raw = open(os.path.join(WORK, 'o1916.bin'), 'rb').read()
codes_vk = np.frombuffer(raw[:((n + 3) // 4) * 4], dtype=np.uint8)[:n].astype(np.int64)
_fin = np.isfinite(probe1916)
_defc = np.zeros(n, dtype=np.int64)
_defc[_fin], _, _ = s3quant.encode_vec('E4M3FN', probe1916[_fin].astype(np.float64))
_defc[~_fin] = [int(cc) for cc in torch.tensor(
    probe1916[~_fin], dtype=torch.float32).to(torch.float8_e4m3fn)
    .view(torch.uint8).tolist()]
tc = np.array(torch_codes(probe1916, 'cuda'), dtype=np.int64)
def first_div(a, b, vals):
    idx = np.where(a != b)[0]
    if len(idx) == 0:
        return None
    j = idx[np.argmin(np.abs(vals[idx]))]
    return {'value': float(vals[j]), 'a': int(a[j]), 'b': int(b[j]),
            'count': int(len(idx))}
res['i1916'] = {
    'n': int(n),
    'vulkan_vs_definition': first_div(codes_vk, _defc, probe1916),
    'torch_gpu_vs_definition': first_div(tc, _defc, probe1916),
    'vulkan_vs_torch_gpu': first_div(codes_vk, tc, probe1916),
}
beat(f"#1916: {res['i1916']}")

# ---------- #447 orientations ----------
beat("#447 orientation ranking")
O = {}
for nm in ('nn', 'nt', 'tn', 'tt'):
    for S in (1024, 2048):
        reps = 12 if S == 1024 else 6
        rc, out, m, ds, lim = run_gemm(f'gemm_{nm}.spv', S, S, S, reps)
        O[f'{nm}_{S}'] = {'ms': m, 'tf': tf_of(m, S, S, S)}
        beat(f"  {nm} {S}^3: {O[f'{nm}_{S}']['tf']:.2f} TF" if m else f"  {nm} {S} FAILED rc={rc}")
res['i447'] = O
res['i447_rocm_record'] = {'source': 'settlement, torch lane, stamped ~2523 MHz',
    '2048': {'NN': 110.64, 'NT': 111.71, 'TN': 108.46, 'TT': 38.25}}

# ---------- #547 push constants ----------
beat("#547 push vs descriptor")
P = {}
for S in (512, 2048):
    rc, out, m0, _, _ = run_gemm('gemm_nn.spv', S, S, S, 12, push=0)
    rc, out, m1, _, _ = run_gemm('gemm_push.spv', S, S, S, 12, push=1)
    P[str(S)] = {'descriptor_ms': m0, 'push_ms': m1,
                 'delta_pct': (m1 - m0) / m0 * 100 if m0 and m1 else None}
    beat(f"  {S}^3: descriptor {m0} ms, push {m1} ms")
res['i547'] = P

# ---------- #546 arrangements ----------
beat("#546 arrangements")
rc, out, m_base, _, limline = run_gemm('gemm_nn.spv', 1024, 1024, 1024, 10)
rc, out, m_comb, _, _ = run_gemm('gemm_nn.spv', 1024, 1024, 1024, 10, combine=1)
res['i546'] = {'limits_line': limline, 'separate_ms': m_base, 'combined_ms': m_comb}
beat(f"  separate {m_base} ms, combined {m_comb} ms; {limline}")
align = None
mm = re.search(r"minStorageBufferOffsetAlignment=(\d+)", limline or "")
if mm: align = int(mm.group(1))
res['i546_misalign'] = {'alignment': align}
if align and align > 2:
    rc, out = sh("./vk_lab gemm gemm_nn.spv 256 256 256 1 0 - 1 2 0", timeout=90)
    res['i546_misalign'] = {'alignment': align, 'offset_plus_bytes': 2,
                            'rc': rc, 'tail': out[-400:]}
    beat(f"  misalign probe rc={rc}")
    rc2, out2 = sh("./vk_host 0", timeout=300)
    res['post_misalign_health'] = {'vk_host_pass': 'HOST PASS' in out2}
    beat(f"  post-misalign health: HOST PASS {'HOST PASS' in out2}")
else:
    res['i546_misalign']['skipped'] = 'alignment <= 2, no sub-alignment offset exists'

# ---------- #655 / #708 cold decomposition ----------
beat("#655/#708 cold decomposition")
C = {}
for tag, args in (('cold_nocache', './vk_lab cold gemm_nn.spv - 0'),
                  ('cold_cache_save', './vk_lab cold gemm_nn.spv pcache.bin 0'),
                  ('cold_cache_load', './vk_lab cold gemm_nn.spv pcache.bin 0'),
                  ('cold_prewarm', './vk_lab cold gemm_nn.spv - 1')):
    rc, out = sh(args, timeout=300)
    C[tag] = {k: v for k, v in re.findall(r"(\w+) ms ([0-9.]+)", out)}
    C[tag]['first_second'] = re.findall(r"FIRST ms ([0-9.]+) SECOND ms ([0-9.]+)", out)
    C[tag]['cache'] = re.findall(r"CACHE (loaded=\d+ bytes=\d+|saved bytes=\d+)", out)
    beat(f"  {tag}: {C[tag]}")
res['i655_708'] = C

# ---------- #1755 tile sizes ----------
beat("#1755 tile/workgroup variants")
Tv = {}
for nm, env in (('t8x8', {'GEMM_LX': '8', 'GEMM_LY': '8'}),
                ('nn16x16', {'GEMM_LX': '16', 'GEMM_LY': '16'}),
                ('t32x8', {'GEMM_LX': '32', 'GEMM_LY': '8'}),
                ('t16x32', {'GEMM_LX': '16', 'GEMM_LY': '32'}),
                ('rt2', {'GEMM_LX': '16', 'GEMM_LY': '16',
                         'GEMM_DVX': '2', 'GEMM_DVY': '2'})):
    spv = 'gemm_nn.spv' if nm == 'nn16x16' else f'gemm_{nm}.spv'
    for S in (1024, 2048):
        reps = 12 if S == 1024 else 6
        rc, out, m, ds, _ = run_gemm(spv, S, S, S, reps, env=env)
        Tv[f'{nm}_{S}'] = {'ms': m, 'tf': tf_of(m, S, S, S)}
        beat(f"  {nm} {S}^3: {Tv[f'{nm}_{S}']['tf']}" if m else f"  {nm} {S} FAIL rc={rc}")
res['i1755'] = Tv

# ---------- #1754 subgroup size ----------
beat("#1754 subgroup size control")
SG = {'limits_line': limline}
for req in (32, 64):
    rc, out, m, ds, _ = run_gemm('gemm_nn.spv', 1024, 1024, 1024, 8, reqsub=req)
    SG[f'req{req}'] = {'rc': rc, 'ms': m, 'tf': tf_of(m, 1024, 1024, 1024),
                       'pipefail': 'PIPEFAIL' in out}
    beat(f"  reqsub {req}: rc={rc} ms={m}")
res['i1754'] = SG

# ---------- #1792 fp16/bf16 emulation variants + native anchor ----------
beat("#1792 emulation variants")
E = {}
for nm in ('f16', 'bf16'):
    if comp.get(f'gemm_{nm}'):
        for S in (1024, 2048):
            reps = 12 if S == 1024 else 6
            rc, out, m, ds, _ = run_gemm(f'gemm_{nm}.spv', S, S, S, reps)
            E[f'{nm}_{S}'] = {'ms': m, 'tf': tf_of(m, S, S, S)}
            beat(f"  {nm} {S}^3: {E[f'{nm}_{S}']['tf']}")
    else:
        E[nm] = 'shader did not compile on this stack'
# native matrix FP8 anchor (torch _scaled_mm, 2048^3 NN, loop median)
qa = (torch.randn(2048, 2048, device='cuda') * 0.05).to(torch.float8_e4m3fn)
qb = (torch.randn(2048, 2048, device='cuda') * 0.05).to(torch.float8_e4m3fn)
sa = torch.tensor(1.0, device='cuda'); sb = torch.tensor(1.0, device='cuda')
for _ in range(3):
    torch._scaled_mm(qa, qb.t(), scale_a=sa, scale_b=sb, out_dtype=torch.float32)
torch.cuda.synchronize()
ts = []
for _ in range(20):
    s = torch.cuda.Event(enable_timing=True); e = torch.cuda.Event(enable_timing=True)
    s.record(); torch._scaled_mm(qa, qb.t(), scale_a=sa, scale_b=sb, out_dtype=torch.float32)
    e.record(); torch.cuda.synchronize()
    ts.append(s.elapsed_time(e))
E['native_scaled_mm_2048_NN_tf'] = 2 * 2048 ** 3 / (sorted(ts)[10] * 1e-3) / 1e12
beat(f"  native _scaled_mm 2048^3 NN: {E['native_scaled_mm_2048_NN_tf']:.1f} TF")
res['i1792'] = E

# ---------- #1860 reproducibility ----------
beat("#1860 reproducibility")
hashes = []
for i in range(5):
    rc, out, m, ds, _ = run_gemm('gemm_nn.spv', 512, 512, 512, 1,
                                 dump=f'dump{i}.bin')
    h = hashlib.sha256(open(os.path.join(WORK, f'dump{i}.bin'), 'rb').read()).hexdigest()
    hashes.append(h)
res['i1860'] = {'hashes': hashes, 'exact_match': len(set(hashes)) == 1,
                'runs': 5}
beat(f"  5 runs, unique hashes: {len(set(hashes))}")

# ---------- #1793 / #1700 disassembly ----------
beat("#1793/#1700 disassembly")
D = {}
for s in ('fp8_gemm', 'fp8_convert', 'fp8_accum', 'gemm_f16'):
    rc, out = sh(f"spirv-dis {s}.spv 2>/dev/null | grep -c '='")
    rc2, ops = sh(f"spirv-dis {s}.spv 2>/dev/null | grep -oE 'Op[A-Za-z0-9]+' | "
                  "sort | uniq -c | sort -rn | head -18")
    coop = sh(f"spirv-dis {s}.spv 2>/dev/null | grep -c CooperativeMatrix")[1]
    D[s] = {'assign_lines': out.strip(), 'top_ops': ops.strip(),
            'coopmat_mentions': coop.strip()}
res['i1793_1700'] = D
beat("disassembly counted")

with open(os.path.join(OUT, 's3_c1.json'), 'w') as f:
    json.dump(res, f, indent=1, default=str)
print("SUMMARY 447:", json.dumps({k: (round(v['tf'], 2) if v['tf'] else None)
                                 for k, v in O.items()}), flush=True)
print("SUMMARY 1755:", json.dumps({k: (round(v['tf'], 2) if v['tf'] else None)
                                   for k, v in Tv.items()}), flush=True)
beat("s3 c1 complete")
