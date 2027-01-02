#!/usr/bin/env python3
"""Discovery grid - job 6: RX 5700 XT (gfx1010) NATIVE session.
Builds gemm_probe1010 (gemm_probe + hgrid mode) for gfx1010, linked
against the Stage-12 hipBLASLt install (~/hipblaslt-gfx1010-install)
with the from-source rocBLAS (~/rocblas-gfx1010-install) first in the
library path. Measures the native grid cells at 2048^3 on the real
operands: fp16/bf16/fp32 (hipblasLt grid, hipblas hgrid fallback),
fp64 (rocBLAS dgemm - never directly measured before), tf32 (rocBLAS
math mode), int8, fp8 e4m3/e5m2 (heuristic expected to refuse),
complex fp32/fp64 (rocBLAS cgemm/zgemm). Errors graded vs Cref2048
(CPU FP64 anchor). Saves cells_job06.json. Maintains the watch-page
activity file per the standing order."""
import base64, json, os, subprocess, sys, time
try:
    import numpy as np
except ImportError:
    if os.environ.get("DISCOVERY_REEXEC") != "1":
        os.environ["DISCOVERY_REEXEC"] = "1"
        os.execv("/usr/bin/python3", ["/usr/bin/python3", os.path.abspath(__file__)])
    raise

def hb(msg):
    print(f"[hb {time.strftime('%H:%M:%S')}] {msg}", flush=True)

def run(cmd, **kw):
    return subprocess.run(cmd, shell=True, capture_output=True, text=True, **kw)

for pat in ("llama-serve[r]", "ggml-rpc-serve[r]", "llama-benc[h]", "llama-cli", "proof120[1]"):
    run(f"pkill -f '{pat}'")

OUT = "~/discovery-9070xt"
OPS = OUT + "/operands"
EMU = OUT + "/emu1010"
os.makedirs(OPS, exist_ok=True); os.makedirs(EMU, exist_ok=True)
sys.path.insert(0, OUT + "/kit")
os.chdir(OUT + "/kit")
import format_simulator as fs

ACT = "~/joe-link/activity.json"
def activity(working_on, state):
    try:
        with open(ACT, "w") as f:
            json.dump({"device": "5700 XT (gfx1010)", "working_on": working_on,
                       "started": time.strftime("%I:%M %p"), "state": state}, f)
    except Exception as e:
        hb(f"activity write failed: {e}")

activity("5700 XT native session - building probe", "running")

# ---- inventory: find the install libraries ----
def findlib(root, soname):
    r = run(f"find {root} -name '{soname}' 2>/dev/null | head -3")
    return [l.strip() for l in r.stdout.splitlines() if l.strip()]

LT_LIBS = findlib("~/hipblaslt-gfx1010-install", "libhipblaslt.so*")
RB_LIBS = findlib("~/rocblas-gfx1010-install", "librocblas.so*")
hb(f"hipblaslt-1010 libs: {LT_LIBS}")
hb(f"rocblas-1010 libs: {RB_LIBS}")
LT_LIBDIR = os.path.dirname(LT_LIBS[0]) if LT_LIBS else ""
RB_LIBDIR = os.path.dirname(RB_LIBS[0]) if RB_LIBS else ""
if not LT_LIBDIR or not RB_LIBDIR:
    hb("INSTALL LIBS MISSING - stopping this session"); activity("5700 XT native session - install libs missing", "done"); sys.exit(1)
LDPATH = f"{LT_LIBDIR}:{RB_LIBDIR}:/opt/rocm/lib"
hb(f"LD path: {LDPATH}")

src = base64.b64decode("Ly8gZ2VtbV9wcm9iZS5jcHAg4oCUIHBhcmFtZXRyaWMgR0VNTSBwcm9iZSBmb3IgdGhlIGRpc2NvdmVyeSBncmlkLgovLyBNb2RlczoKLy8gICBncmlkIDogcmVhbCBvcGVyYW5kcyBmcm9tIGZpbGVzLCBmaXhlZCBjb252ZW50aW9uIOKAlCBBIGZpbGUgaXMKLy8gICAgICAgICAgcm93LW1ham9yIFtNLEtdLCBCIGZpbGUgaXMgcm93LW1ham9yIFtLLE5dOyBpbnRlcm5hbGx5IGEKLy8gICAgICAgICAgY29sLW1ham9yIFRUIGNhbGwgc28gdGhlIEMgZmlsZSBjb21lcyBvdXQgcm93LW1ham9yIFtOLE1dCi8vICAgICAgICAgIHRyYW5zcG9zZWQgdmlldyAoZHJpdmVyIHJlc2hhcGVzKS4gQyB3cml0dGVuIGFzIGZwMzIKLy8gICAgICAgICAgKG9yIGludDMyIGZvciBpbnQ4KS4KLy8gICBzY2FuIDogc3ludGhldGljIHNxdWFyZSBvcGVyYW5kcyAoRGVjLXByb2JlIGZpbGwgcGF0dGVybiksIGxpdGVyYWwKLy8gICAgICAgICAgY29sLW1ham9yIG9yaWVudGF0aW9uIGZsYWdzLCB0aW1lcyBFVkVSWSBoZXVyaXN0aWMgYWxnby4KLy8gICB0ZjMyIDogcm9jQkxBUyBoaXBibGFzR2VtbUV4IGZwMzIgd2l0aCBURjMyIG1hdGggbW9kZSBpZiB0aGUKLy8gICAgICAgICAgaGVhZGVycyBwcm92aWRlIGl0IChncmlkIGNvbnZlbnRpb24sIEMgZnAzMiBvdXQpLgovLyAgIGRnZW1tOiByb2NCTEFTIGhpcGJsYXNEZ2VtbSAoZ3JpZCBjb252ZW50aW9uLCBDIGZwNjQgb3V0KS4KLy8gICBjZ2VtbS96Z2VtbTogcm9jQkxBUyBjb21wbGV4IChncmlkIGNvbnZlbnRpb247IEEvQiBmaWxlcyBob2xkCi8vICAgICAgICAgIGludGVybGVhdmVkIHJlLGltIHBhaXJzIGluIHRoZSBncmlkIG9wZXJhbmQgbGF5b3V0KS4KLy8gQWx3YXlzIHByaW50cyB0aGUgZGV2aWNlIGxpc3QgYW5kIHRoZSBhcmNoIG9mIHRoZSBkZXZpY2UgdXNlZC4KI2luY2x1ZGUgPGhpcC9oaXBfcnVudGltZS5oPgojaW5jbHVkZSA8aGlwL2hpcF9mcDguaD4KI2luY2x1ZGUgPGhpcC9oaXBfZnAxNi5oPgojaW5jbHVkZSA8aGlwYmxhc2x0L2hpcGJsYXNsdC5oPgojaW5jbHVkZSA8aGlwYmxhcy9oaXBibGFzLmg+CiNpbmNsdWRlIDxjc3RkaW8+CiNpbmNsdWRlIDxjc3RkbGliPgojaW5jbHVkZSA8Y3N0cmluZz4KI2luY2x1ZGUgPHN0cmluZz4KI2luY2x1ZGUgPHZlY3Rvcj4KCnN0YXRpYyB2b2lkIGRpZShjb25zdCBjaGFyKiBtLCBpbnQgcykgeyBwcmludGYoIkZBVEFMICVzIHN0YXR1cz0lZFxuIiwgbSwgcyk7IGV4aXQoMik7IH0KI2RlZmluZSBDSyh4KSBkbyB7IGF1dG8gX3MgPSAoeCk7IGlmIChfcykgZGllKCN4LCAoaW50KV9zKTsgfSB3aGlsZSAoMCkKCnN0YXRpYyBzdGQ6OnZlY3RvcjxjaGFyPiByZWFkZmlsZShjb25zdCBjaGFyKiBwKSB7CiAgICBGSUxFKiBmID0gZm9wZW4ocCwgInJiIik7CiAgICBpZiAoIWYpIHsgcHJpbnRmKCJGQVRBTCBjYW5ub3Qgb3BlbiAlc1xuIiwgcCk7IGV4aXQoMik7IH0KICAgIGZzZWVrKGYsIDAsIFNFRUtfRU5EKTsgbG9uZyBuID0gZnRlbGwoZik7IGZzZWVrKGYsIDAsIFNFRUtfU0VUKTsKICAgIHN0ZDo6dmVjdG9yPGNoYXI+IGIobik7CiAgICBpZiAobiAmJiBmcmVhZChiLmRhdGEoKSwgMSwgbiwgZikgIT0gKHNpemVfdCluKSB7IHByaW50ZigiRkFUQUwgc2hvcnQgcmVhZCAlc1xuIiwgcCk7IGV4aXQoMik7IH0KICAgIGZjbG9zZShmKTsgcmV0dXJuIGI7Cn0Kc3RhdGljIHZvaWQgd3JpdGVmaWxlKGNvbnN0IGNoYXIqIHAsIGNvbnN0IHZvaWQqIGQsIHNpemVfdCBuKSB7CiAgICBGSUxFKiBmID0gZm9wZW4ocCwgIndiIik7IGZ3cml0ZShkLCAxLCBuLCBmKTsgZmNsb3NlKGYpOwp9CgpzdGF0aWMgaW50IHBpY2tfZGV2aWNlKGNvbnN0IGNoYXIqIGFyY2hfc3ViKSB7CiAgICBpbnQgbiA9IDA7IGhpcEdldERldmljZUNvdW50KCZuKTsKICAgIGludCBjaG9zZW4gPSAtMTsKICAgIGZvciAoaW50IGkgPSAwOyBpIDwgbjsgaSsrKSB7CiAgICAgICAgaGlwRGV2aWNlUHJvcF90IHByOyBoaXBHZXREZXZpY2VQcm9wZXJ0aWVzKCZwciwgaSk7CiAgICAgICAgcHJpbnRmKCJERVZJQ0UgJWQgbmFtZT0lcyBhcmNoPSVzXG4iLCBpLCBwci5uYW1lLCBwci5nY25BcmNoTmFtZSk7CiAgICAgICAgaWYgKHN0cnN0cihwci5nY25BcmNoTmFtZSwgYXJjaF9zdWIpKSBjaG9zZW4gPSBpOwogICAgfQogICAgaWYgKGNob3NlbiA8IDApIHsgcHJpbnRmKCJGQVRBTCBubyBkZXZpY2UgbWF0Y2hpbmcgJXNcbiIsIGFyY2hfc3ViKTsgZXhpdCgyKTsgfQogICAgaGlwU2V0RGV2aWNlKGNob3Nlbik7CiAgICBwcmludGYoIlVTSU5HIGRldmljZSAlZFxuIiwgY2hvc2VuKTsKICAgIHJldHVybiBjaG9zZW47Cn0KCnN0cnVjdCBBcmdzIHsKICAgIHN0ZDo6c3RyaW5nIG1vZGUgPSAiZ3JpZCIsIGR0eXBlID0gImZwMTYiLCBhcmNoID0gImdmeDEyMDEiOwogICAgc3RkOjpzdHJpbmcgYWZpbGUsIGJmaWxlLCBjZmlsZTsKICAgIGludCBNID0gMjA0OCwgTiA9IDIwNDgsIEsgPSAyMDQ4LCByZXBzID0gMjAsIGFsZ29faW5kZXggPSAwOwogICAgY2hhciB0YSA9ICdUJywgdGIgPSAnVCc7CiAgICBmbG9hdCBhc2NhbGUgPSAxLjBmLCBic2NhbGUgPSAxLjBmOwogICAgYm9vbCBsaXN0X2FsZ29zID0gZmFsc2U7Cn07CnN0YXRpYyBBcmdzIHBhcnNlKGludCBhcmdjLCBjaGFyKiogYXJndikgewogICAgQXJncyBhOwogICAgZm9yIChpbnQgaSA9IDE7IGkgKyAxIDwgYXJnYzsgaSArPSAyKSB7CiAgICAgICAgc3RkOjpzdHJpbmcgayA9IGFyZ3ZbaV0sIHYgPSBhcmd2W2kgKyAxXTsKICAgICAgICBpZiAoayA9PSAiLS1tb2RlIikgYS5tb2RlID0gdjsKICAgICAgICBlbHNlIGlmIChrID09ICItLWR0eXBlIikgYS5kdHlwZSA9IHY7CiAgICAgICAgZWxzZSBpZiAoayA9PSAiLS1hcmNoIikgYS5hcmNoID0gdjsKICAgICAgICBlbHNlIGlmIChrID09ICItLWEiKSBhLmFmaWxlID0gdjsKICAgICAgICBlbHNlIGlmIChrID09ICItLWIiKSBhLmJmaWxlID0gdjsKICAgICAgICBlbHNlIGlmIChrID09ICItLWMiKSBhLmNmaWxlID0gdjsKICAgICAgICBlbHNlIGlmIChrID09ICItLW0iKSBhLk0gPSBhdG9pKHYuY19zdHIoKSk7CiAgICAgICAgZWxzZSBpZiAoayA9PSAiLS1uIikgYS5OID0gYXRvaSh2LmNfc3RyKCkpOwogICAgICAgIGVsc2UgaWYgKGsgPT0gIi0tayIpIGEuSyA9IGF0b2kodi5jX3N0cigpKTsKICAgICAgICBlbHNlIGlmIChrID09ICItLXJlcHMiKSBhLnJlcHMgPSBhdG9pKHYuY19zdHIoKSk7CiAgICAgICAgZWxzZSBpZiAoayA9PSAiLS1hbGdvLWluZGV4IikgYS5hbGdvX2luZGV4ID0gYXRvaSh2LmNfc3RyKCkpOwogICAgICAgIGVsc2UgaWYgKGsgPT0gIi0tdGEiKSBhLnRhID0gdlswXTsKICAgICAgICBlbHNlIGlmIChrID09ICItLXRiIikgYS50YiA9IHZbMF07CiAgICAgICAgZWxzZSBpZiAoayA9PSAiLS1hc2NhbGUiKSBhLmFzY2FsZSA9IGF0b2Yodi5jX3N0cigpKTsKICAgICAgICBlbHNlIGlmIChrID09ICItLWJzY2FsZSIpIGEuYnNjYWxlID0gYXRvZih2LmNfc3RyKCkpOwogICAgICAgIGVsc2UgaWYgKGsgPT0gIi0tbGlzdC1hbGdvcyIpIGEubGlzdF9hbGdvcyA9IGF0b2kodi5jX3N0cigpKSAhPSAwOwogICAgfQogICAgcmV0dXJuIGE7Cn0KCnN0YXRpYyBoaXBEYXRhVHlwZSBkdHlwZV9vZihjb25zdCBzdGQ6OnN0cmluZyYgZCkgewogICAgaWYgKGQgPT0gImZwMTYiKSByZXR1cm4gSElQX1JfMTZGOwogICAgaWYgKGQgPT0gImJmMTYiKSByZXR1cm4gSElQX1JfMTZCRjsKICAgIGlmIChkID09ICJmcDMyIikgcmV0dXJuIEhJUF9SXzMyRjsKICAgIGlmIChkID09ICJpbnQ4IikgcmV0dXJuIEhJUF9SXzhJOwogICAgaWYgKGQgPT0gImZwOGU0bTMiKSByZXR1cm4gSElQX1JfOEZfRTRNMzsKICAgIGlmIChkID09ICJmcDhlNW0yIikgcmV0dXJuIEhJUF9SXzhGX0U1TTI7CiAgICBwcmludGYoIkZBVEFMIGJhZCBkdHlwZSAlc1xuIiwgZC5jX3N0cigpKTsgZXhpdCgyKTsKfQpzdGF0aWMgc2l6ZV90IGR0eXBlX2J5dGVzKGNvbnN0IHN0ZDo6c3RyaW5nJiBkKSB7CiAgICBpZiAoZCA9PSAiZnAxNiIgfHwgZCA9PSAiYmYxNiIpIHJldHVybiAyOwogICAgaWYgKGQgPT0gImZwMzIiKSByZXR1cm4gNDsKICAgIHJldHVybiAxOwp9CgovLyBUaW1lZCBydW4gd2l0aCBwcm9wZXIgd29ya3NwYWNlIGhhbmRsaW5nIHZpYSBhIGhldXJpc3RpYyByZXN1bHQuCnN0YXRpYyBkb3VibGUgdGltZWRfbHQoaGlwYmxhc0x0SGFuZGxlX3QgaCwgaGlwYmxhc0x0TWF0bXVsRGVzY190IGRlc2MsCiAgICAgICAgICAgICAgICAgICAgICAgaGlwYmxhc0x0TWF0cml4TGF5b3V0X3QgbEEsIGhpcGJsYXNMdE1hdHJpeExheW91dF90IGxCLAogICAgICAgICAgICAgICAgICAgICAgIGhpcGJsYXNMdE1hdHJpeExheW91dF90IGxDLCBjb25zdCB2b2lkKiBhbHBoYSwKICAgICAgICAgICAgICAgICAgICAgICBjb25zdCB2b2lkKiBkQSwgY29uc3Qgdm9pZCogZEIsIGNvbnN0IHZvaWQqIGJldGEsIHZvaWQqIGRDLAogICAgICAgICAgICAgICAgICAgICAgIGhpcGJsYXNMdE1hdG11bEhldXJpc3RpY1Jlc3VsdF90JiByZXMsIGludCBNLCBpbnQgTiwgaW50IEssCiAgICAgICAgICAgICAgICAgICAgICAgaW50IHJlcHMsIGJvb2wqIG9rKSB7CiAgICB2b2lkKiBkd3MgPSBudWxscHRyOwogICAgaWYgKHJlcy53b3Jrc3BhY2VTaXplKSBDSyhoaXBNYWxsb2MoJmR3cywgcmVzLndvcmtzcGFjZVNpemUpKTsKICAgIGhpcGJsYXNTdGF0dXNfdCBzID0gaGlwYmxhc0x0TWF0bXVsKGgsIGRlc2MsIGFscGhhLCBkQSwgbEEsIGRCLCBsQiwgYmV0YSwKICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIGRDLCBsQywgZEMsIGxDLCAmcmVzLmFsZ28sIGR3cywgcmVzLndvcmtzcGFjZVNpemUsIDApOwogICAgaWYgKHMgIT0gSElQQkxBU19TVEFUVVNfU1VDQ0VTUykgeyAqb2sgPSBmYWxzZTsgaWYgKGR3cykgaGlwRnJlZShkd3MpOyByZXR1cm4gLShkb3VibGUpczsgfQogICAgaGlwRXZlbnRfdCBlMCwgZTE7IGhpcEV2ZW50Q3JlYXRlKCZlMCk7IGhpcEV2ZW50Q3JlYXRlKCZlMSk7CiAgICBDSyhoaXBEZXZpY2VTeW5jaHJvbml6ZSgpKTsKICAgIGhpcEV2ZW50UmVjb3JkKGUwKTsKICAgIGZvciAoaW50IGkgPSAwOyBpIDwgcmVwczsgaSsrKQogICAgICAgIGhpcGJsYXNMdE1hdG11bChoLCBkZXNjLCBhbHBoYSwgZEEsIGxBLCBkQiwgbEIsIGJldGEsIGRDLCBsQywgZEMsIGxDLAogICAgICAgICAgICAgICAgICAgICAgICAmcmVzLmFsZ28sIGR3cywgcmVzLndvcmtzcGFjZVNpemUsIDApOwogICAgaGlwRXZlbnRSZWNvcmQoZTEpOyBDSyhoaXBEZXZpY2VTeW5jaHJvbml6ZSgpKTsKICAgIGZsb2F0IG1zID0gMDsgaGlwRXZlbnRFbGFwc2VkVGltZSgmbXMsIGUwLCBlMSk7CiAgICBpZiAoZHdzKSBoaXBGcmVlKGR3cyk7CiAgICAqb2sgPSB0cnVlOwogICAgZG91YmxlIHNlYyA9IChtcyAvIHJlcHMpIC8gMTAwMC4wOwogICAgcmV0dXJuIDIuMCAqIE0gKiBOICogSyAvIHNlYyAvIDFlMTI7Cn0KCmludCBtYWluKGludCBhcmdjLCBjaGFyKiogYXJndikgewogICAgQXJncyBBID0gcGFyc2UoYXJnYywgYXJndik7CiAgICBwaWNrX2RldmljZShBLmFyY2guY19zdHIoKSk7CiAgICBpbnQgTSA9IEEuTSwgTiA9IEEuTiwgSyA9IEEuSzsKCiAgICBpZiAoQS5tb2RlID09ICJkZ2VtbSIgfHwgQS5tb2RlID09ICJ0ZjMyIiB8fCBBLm1vZGUgPT0gImNnZW1tIiB8fCBBLm1vZGUgPT0gInpnZW1tIiB8fCBBLm1vZGUgPT0gImhncmlkIikgewogICAgICAgIC8vIHJvY0JMQVMgcGF0aCwgZ3JpZCBjb252ZW50aW9uIChzZWUgZmlsZSBoZWFkZXIpLgogICAgICAgIGhpcGJsYXNIYW5kbGVfdCBoOyBDSyhoaXBibGFzQ3JlYXRlKCZoKSk7CiAgICAgICAgYXV0byBBaG9zdCA9IHJlYWRmaWxlKEEuYWZpbGUuY19zdHIoKSk7CiAgICAgICAgYXV0byBCaG9zdCA9IHJlYWRmaWxlKEEuYmZpbGUuY19zdHIoKSk7CiAgICAgICAgdm9pZCAqZEEsICpkQiwgKmRDOwogICAgICAgIENLKGhpcE1hbGxvYygmZEEsIEFob3N0LnNpemUoKSkpOyBDSyhoaXBNYWxsb2MoJmRCLCBCaG9zdC5zaXplKCkpKTsKICAgICAgICBDSyhoaXBNZW1jcHkoZEEsIEFob3N0LmRhdGEoKSwgQWhvc3Quc2l6ZSgpLCBoaXBNZW1jcHlIb3N0VG9EZXZpY2UpKTsKICAgICAgICBDSyhoaXBNZW1jcHkoZEIsIEJob3N0LmRhdGEoKSwgQmhvc3Quc2l6ZSgpLCBoaXBNZW1jcHlIb3N0VG9EZXZpY2UpKTsKICAgICAgICBoaXBFdmVudF90IGUwLCBlMTsgaGlwRXZlbnRDcmVhdGUoJmUwKTsgaGlwRXZlbnRDcmVhdGUoJmUxKTsKICAgICAgICBpZiAoQS5tb2RlID09ICJkZ2VtbSIpIHsKICAgICAgICAgICAgQ0soaGlwTWFsbG9jKCZkQywgKHNpemVfdClNICogTiAqIDgpKTsKICAgICAgICAgICAgZG91YmxlIGFscGhhID0gMS4wLCBiZXRhID0gMC4wOwogICAgICAgICAgICBhdXRvIGNhbGwgPSBbJl0oKSB7CiAgICAgICAgICAgICAgICByZXR1cm4gaGlwYmxhc0RnZW1tKGgsIEhJUEJMQVNfT1BfVCwgSElQQkxBU19PUF9ULCBNLCBOLCBLLCAmYWxwaGEsCiAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIChjb25zdCBkb3VibGUqKWRBLCBLLCAoY29uc3QgZG91YmxlKilkQiwgTiwgJmJldGEsIChkb3VibGUqKWRDLCBNKTsKICAgICAgICAgICAgfTsKICAgICAgICAgICAgQ0soY2FsbCgpKTsgQ0soaGlwRGV2aWNlU3luY2hyb25pemUoKSk7CiAgICAgICAgICAgIGhpcEV2ZW50UmVjb3JkKGUwKTsKICAgICAgICAgICAgZm9yIChpbnQgaSA9IDA7IGkgPCBBLnJlcHM7IGkrKykgY2FsbCgpOwogICAgICAgICAgICBoaXBFdmVudFJlY29yZChlMSk7IENLKGhpcERldmljZVN5bmNocm9uaXplKCkpOwogICAgICAgICAgICBmbG9hdCBtcyA9IDA7IGhpcEV2ZW50RWxhcHNlZFRpbWUoJm1zLCBlMCwgZTEpOwogICAgICAgICAgICBzdGQ6OnZlY3Rvcjxkb3VibGU+IEMoKHNpemVfdClNICogTik7CiAgICAgICAgICAgIENLKGhpcE1lbWNweShDLmRhdGEoKSwgZEMsIEMuc2l6ZSgpICogOCwgaGlwTWVtY3B5RGV2aWNlVG9Ib3N0KSk7CiAgICAgICAgICAgIHdyaXRlZmlsZShBLmNmaWxlLmNfc3RyKCksIEMuZGF0YSgpLCBDLnNpemUoKSAqIDgpOwogICAgICAgICAgICBwcmludGYoIlJFU1VMVCBtb2RlPWRnZW1tIHRmPSUuM2YgbXM9JS4zZlxuIiwgMi4wICogTSAqIE4gKiBLIC8gKChtcyAvIEEucmVwcykgLyAxMDAwLjApIC8gMWUxMiwgbXMgLyBBLnJlcHMpOwogICAgICAgICAgICByZXR1cm4gMDsKICAgICAgICB9CiAgICAgICAgaWYgKEEubW9kZSA9PSAidGYzMiIpIHsKI2lmZGVmIEhJUEJMQVNfVEYzMl9URU5TT1JfT1BfTUFUSAogICAgICAgICAgICBDSyhoaXBibGFzU2V0TWF0aE1vZGUoaCwgSElQQkxBU19URjMyX1RFTlNPUl9PUF9NQVRIKSk7CiAgICAgICAgICAgIHByaW50ZigiVEYzMiBtYXRoIG1vZGUgc2V0XG4iKTsKI2Vsc2UKICAgICAgICAgICAgcHJpbnRmKCJSRVNVTFQgbW9kZT10ZjMyIHRmPS0xIG1zPS0xIG5vdGU9SElQQkxBU19URjMyX1RFTlNPUl9PUF9NQVRIIG5vdCBpbiBoZWFkZXJzXG4iKTsKICAgICAgICAgICAgcmV0dXJuIDA7CiNlbmRpZgogICAgICAgICAgICBDSyhoaXBNYWxsb2MoJmRDLCAoc2l6ZV90KU0gKiBOICogNCkpOwogICAgICAgICAgICBmbG9hdCBhbHBoYSA9IDEuMGYsIGJldGEgPSAwLjBmOwogICAgICAgICAgICBhdXRvIGNhbGwgPSBbJl0oKSB7CiAgICAgICAgICAgICAgICByZXR1cm4gaGlwYmxhc0dlbW1FeChoLCBISVBCTEFTX09QX1QsIEhJUEJMQVNfT1BfVCwgTSwgTiwgSywgJmFscGhhLAogICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgZEEsIEhJUF9SXzMyRiwgSywgZEIsIEhJUF9SXzMyRiwgTiwgJmJldGEsCiAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICBkQywgSElQX1JfMzJGLCBNLCBISVBCTEFTX0NPTVBVVEVfMzJGLCBISVBCTEFTX0dFTU1fREVGQVVMVCk7CiAgICAgICAgICAgIH07CiAgICAgICAgICAgIGF1dG8gczAgPSBjYWxsKCk7CiAgICAgICAgICAgIGlmIChzMCAhPSBISVBCTEFTX1NUQVRVU19TVUNDRVNTKSB7IHByaW50ZigiUkVTVUxUIG1vZGU9dGYzMiB0Zj0tMSBtcz0tMSBnZW1tZXhfc3RhdHVzPSVkXG4iLCAoaW50KXMwKTsgcmV0dXJuIDA7IH0KICAgICAgICAgICAgQ0soaGlwRGV2aWNlU3luY2hyb25pemUoKSk7CiAgICAgICAgICAgIGhpcEV2ZW50UmVjb3JkKGUwKTsKICAgICAgICAgICAgZm9yIChpbnQgaSA9IDA7IGkgPCBBLnJlcHM7IGkrKykgY2FsbCgpOwogICAgICAgICAgICBoaXBFdmVudFJlY29yZChlMSk7IENLKGhpcERldmljZVN5bmNocm9uaXplKCkpOwogICAgICAgICAgICBmbG9hdCBtcyA9IDA7IGhpcEV2ZW50RWxhcHNlZFRpbWUoJm1zLCBlMCwgZTEpOwogICAgICAgICAgICBzdGQ6OnZlY3RvcjxmbG9hdD4gQygoc2l6ZV90KU0gKiBOKTsKICAgICAgICAgICAgQ0soaGlwTWVtY3B5KEMuZGF0YSgpLCBkQywgQy5zaXplKCkgKiA0LCBoaXBNZW1jcHlEZXZpY2VUb0hvc3QpKTsKICAgICAgICAgICAgd3JpdGVmaWxlKEEuY2ZpbGUuY19zdHIoKSwgQy5kYXRhKCksIEMuc2l6ZSgpICogNCk7CiAgICAgICAgICAgIHByaW50ZigiUkVTVUxUIG1vZGU9dGYzMiB0Zj0lLjNmIG1zPSUuM2ZcbiIsIDIuMCAqIE0gKiBOICogSyAvICgobXMgLyBBLnJlcHMpIC8gMTAwMC4wKSAvIDFlMTIsIG1zIC8gQS5yZXBzKTsKICAgICAgICAgICAgcmV0dXJuIDA7CiAgICAgICAgfQogICAgICAgIGlmIChBLm1vZGUgPT0gImhncmlkIikgewogICAgICAgICAgICAvLyBoaXBibGFzIEdlbW1FeCByb3V0ZSAocm9jQkxBUyB1bmRlcm5lYXRoKSwgZ3JpZCBjb252ZW50aW9uLgogICAgICAgICAgICAvLyBkdHlwZTogZnAxNi9iZjE2L2ZwMzIgLT4gQyBmcDMyOyBpbnQ4IC0+IEMgaW50MzIuCiAgICAgICAgICAgIGJvb2wgaXM4ID0gKEEuZHR5cGUgPT0gImludDgiKTsKICAgICAgICAgICAgaGlwRGF0YVR5cGUgYXQgPSBkdHlwZV9vZihBLmR0eXBlKTsKICAgICAgICAgICAgaGlwRGF0YVR5cGUgY3QgPSBpczggPyBISVBfUl8zMkkgOiBISVBfUl8zMkY7CiAgICAgICAgICAgIGhpcGJsYXNDb21wdXRlVHlwZV90IGNvbXAgPSBpczggPyBISVBCTEFTX0NPTVBVVEVfMzJJIDogSElQQkxBU19DT01QVVRFXzMyRjsKICAgICAgICAgICAgc2l6ZV90IGNzeiA9IChzaXplX3QpTSAqIE4gKiA0OwogICAgICAgICAgICBDSyhoaXBNYWxsb2MoJmRDLCBjc3opKTsKICAgICAgICAgICAgZmxvYXQgYWYgPSAxLjBmLCBiZiA9IDAuMGY7IGludCBhaSA9IDEsIGJpID0gMDsKICAgICAgICAgICAgY29uc3Qgdm9pZCogYWxwaGEgPSBpczggPyAoY29uc3Qgdm9pZCopJmFpIDogKGNvbnN0IHZvaWQqKSZhZjsKICAgICAgICAgICAgY29uc3Qgdm9pZCogYmV0YSA9IGlzOCA/IChjb25zdCB2b2lkKikmYmkgOiAoY29uc3Qgdm9pZCopJmJmOwogICAgICAgICAgICBhdXRvIGNhbGwgPSBbJl0oKSB7CiAgICAgICAgICAgICAgICByZXR1cm4gaGlwYmxhc0dlbW1FeChoLCBISVBCTEFTX09QX1QsIEhJUEJMQVNfT1BfVCwgTSwgTiwgSywgYWxwaGEsCiAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICBkQSwgYXQsIEssIGRCLCBhdCwgTiwgYmV0YSwgZEMsIGN0LCBNLCBjb21wLCBISVBCTEFTX0dFTU1fREVGQVVMVCk7CiAgICAgICAgICAgIH07CiAgICAgICAgICAgIGF1dG8gczAgPSBjYWxsKCk7CiAgICAgICAgICAgIGlmIChzMCAhPSBISVBCTEFTX1NUQVRVU19TVUNDRVNTKSB7IHByaW50ZigiUkVTVUxUIG1vZGU9aGdyaWQgZHR5cGU9JXMgdGY9LTEgZ2VtbWV4X3N0YXR1cz0lZFxuIiwgQS5kdHlwZS5jX3N0cigpLCAoaW50KXMwKTsgcmV0dXJuIDA7IH0KICAgICAgICAgICAgQ0soaGlwRGV2aWNlU3luY2hyb25pemUoKSk7CiAgICAgICAgICAgIGhpcEV2ZW50UmVjb3JkKGUwKTsKICAgICAgICAgICAgZm9yIChpbnQgaSA9IDA7IGkgPCBBLnJlcHM7IGkrKykgY2FsbCgpOwogICAgICAgICAgICBoaXBFdmVudFJlY29yZChlMSk7IENLKGhpcERldmljZVN5bmNocm9uaXplKCkpOwogICAgICAgICAgICBmbG9hdCBtcyA9IDA7IGhpcEV2ZW50RWxhcHNlZFRpbWUoJm1zLCBlMCwgZTEpOwogICAgICAgICAgICBzdGQ6OnZlY3RvcjxjaGFyPiBDKGNzeik7CiAgICAgICAgICAgIENLKGhpcE1lbWNweShDLmRhdGEoKSwgZEMsIGNzeiwgaGlwTWVtY3B5RGV2aWNlVG9Ib3N0KSk7CiAgICAgICAgICAgIHdyaXRlZmlsZShBLmNmaWxlLmNfc3RyKCksIEMuZGF0YSgpLCBjc3opOwogICAgICAgICAgICBwcmludGYoIlJFU1VMVCBtb2RlPWhncmlkIGR0eXBlPSVzIHRmPSUuM2YgbXM9JS4zZlxuIiwgQS5kdHlwZS5jX3N0cigpLAogICAgICAgICAgICAgICAgICAgMi4wICogTSAqIE4gKiBLIC8gKChtcyAvIEEucmVwcykgLyAxMDAwLjApIC8gMWUxMiwgbXMgLyBBLnJlcHMpOwogICAgICAgICAgICByZXR1cm4gMDsKICAgICAgICB9CiAgICAgICAgLy8gY29tcGxleCBwYXRoczogZWxlbWVudCA9IDIgZmxvYXRzIChjZ2VtbSkgb3IgMiBkb3VibGVzICh6Z2VtbSkKICAgICAgICBib29sIGlzeiA9IChBLm1vZGUgPT0gInpnZW1tIik7CiAgICAgICAgc2l6ZV90IGVzeiA9IGlzeiA/IDE2IDogODsKICAgICAgICBDSyhoaXBNYWxsb2MoJmRDLCAoc2l6ZV90KU0gKiBOICogZXN6KSk7CiAgICAgICAgaGlwRXZlbnRSZWNvcmQoZTApOyAvLyByZXVzZSBldmVudHM7IHJlYWwgdGltaW5nIGJlbG93CiAgICAgICAgaWYgKCFpc3opIHsKICAgICAgICAgICAgaGlwQ29tcGxleCBhbHBoYXsxLjBmLCAwLjBmfSwgYmV0YXswLjBmLCAwLjBmfTsKICAgICAgICAgICAgYXV0byBjYWxsID0gWyZdKCkgewogICAgICAgICAgICAgICAgcmV0dXJuIGhpcGJsYXNDZ2VtbShoLCBISVBCTEFTX09QX1QsIEhJUEJMQVNfT1BfVCwgTSwgTiwgSywgJmFscGhhLAogICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAoY29uc3QgaGlwQ29tcGxleCopZEEsIEssIChjb25zdCBoaXBDb21wbGV4KilkQiwgTiwKICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgJmJldGEsIChoaXBDb21wbGV4KilkQywgTSk7CiAgICAgICAgICAgIH07CiAgICAgICAgICAgIENLKGNhbGwoKSk7IENLKGhpcERldmljZVN5bmNocm9uaXplKCkpOwogICAgICAgICAgICBoaXBFdmVudFJlY29yZChlMCk7CiAgICAgICAgICAgIGZvciAoaW50IGkgPSAwOyBpIDwgQS5yZXBzOyBpKyspIGNhbGwoKTsKICAgICAgICAgICAgaGlwRXZlbnRSZWNvcmQoZTEpOyBDSyhoaXBEZXZpY2VTeW5jaHJvbml6ZSgpKTsKICAgICAgICAgICAgZmxvYXQgbXMgPSAwOyBoaXBFdmVudEVsYXBzZWRUaW1lKCZtcywgZTAsIGUxKTsKICAgICAgICAgICAgc3RkOjp2ZWN0b3I8Y2hhcj4gQygoc2l6ZV90KU0gKiBOICogZXN6KTsKICAgICAgICAgICAgQ0soaGlwTWVtY3B5KEMuZGF0YSgpLCBkQywgQy5zaXplKCksIGhpcE1lbWNweURldmljZVRvSG9zdCkpOwogICAgICAgICAgICB3cml0ZWZpbGUoQS5jZmlsZS5jX3N0cigpLCBDLmRhdGEoKSwgQy5zaXplKCkpOwogICAgICAgICAgICBwcmludGYoIlJFU1VMVCBtb2RlPWNnZW1tIHRmPSUuM2YgbXM9JS4zZiAoY29tcGxleCBmbG9wcyBjb3VudGVkIDR4IHJlYWwpXG4iLAogICAgICAgICAgICAgICAgICAgOC4wICogTSAqIE4gKiBLIC8gKChtcyAvIEEucmVwcykgLyAxMDAwLjApIC8gMWUxMiwgbXMgLyBBLnJlcHMpOwogICAgICAgICAgICByZXR1cm4gMDsKICAgICAgICB9IGVsc2UgewogICAgICAgICAgICBoaXBEb3VibGVDb21wbGV4IGFscGhhezEuMCwgMC4wfSwgYmV0YXswLjAsIDAuMH07CiAgICAgICAgICAgIGF1dG8gY2FsbCA9IFsmXSgpIHsKICAgICAgICAgICAgICAgIHJldHVybiBoaXBibGFzWmdlbW0oaCwgSElQQkxBU19PUF9ULCBISVBCTEFTX09QX1QsIE0sIE4sIEssICZhbHBoYSwKICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgKGNvbnN0IGhpcERvdWJsZUNvbXBsZXgqKWRBLCBLLCAoY29uc3QgaGlwRG91YmxlQ29tcGxleCopZEIsIE4sCiAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICZiZXRhLCAoaGlwRG91YmxlQ29tcGxleCopZEMsIE0pOwogICAgICAgICAgICB9OwogICAgICAgICAgICBDSyhjYWxsKCkpOyBDSyhoaXBEZXZpY2VTeW5jaHJvbml6ZSgpKTsKICAgICAgICAgICAgaGlwRXZlbnRSZWNvcmQoZTApOwogICAgICAgICAgICBmb3IgKGludCBpID0gMDsgaSA8IEEucmVwczsgaSsrKSBjYWxsKCk7CiAgICAgICAgICAgIGhpcEV2ZW50UmVjb3JkKGUxKTsgQ0soaGlwRGV2aWNlU3luY2hyb25pemUoKSk7CiAgICAgICAgICAgIGZsb2F0IG1zID0gMDsgaGlwRXZlbnRFbGFwc2VkVGltZSgmbXMsIGUwLCBlMSk7CiAgICAgICAgICAgIHN0ZDo6dmVjdG9yPGNoYXI+IEMoKHNpemVfdClNICogTiAqIGVzeik7CiAgICAgICAgICAgIENLKGhpcE1lbWNweShDLmRhdGEoKSwgZEMsIEMuc2l6ZSgpLCBoaXBNZW1jcHlEZXZpY2VUb0hvc3QpKTsKICAgICAgICAgICAgd3JpdGVmaWxlKEEuY2ZpbGUuY19zdHIoKSwgQy5kYXRhKCksIEMuc2l6ZSgpKTsKICAgICAgICAgICAgcHJpbnRmKCJSRVNVTFQgbW9kZT16Z2VtbSB0Zj0lLjNmIG1zPSUuM2YgKGNvbXBsZXggZmxvcHMgY291bnRlZCA0eCByZWFsKVxuIiwKICAgICAgICAgICAgICAgICAgIDguMCAqIE0gKiBOICogSyAvICgobXMgLyBBLnJlcHMpIC8gMTAwMC4wKSAvIDFlMTIsIG1zIC8gQS5yZXBzKTsKICAgICAgICAgICAgcmV0dXJuIDA7CiAgICAgICAgfQogICAgfQoKICAgIC8vIC0tLS0gaGlwYmxhc0x0IG1vZGVzOiBncmlkICsgc2NhbiAtLS0tCiAgICBoaXBEYXRhVHlwZSBkdCA9IGR0eXBlX29mKEEuZHR5cGUpOwogICAgc2l6ZV90IGViID0gZHR5cGVfYnl0ZXMoQS5kdHlwZSk7CiAgICBib29sIGlzZnA4ID0gKEEuZHR5cGUgPT0gImZwOGU0bTMiIHx8IEEuZHR5cGUgPT0gImZwOGU1bTIiKTsKICAgIGJvb2wgaXNpbnQ4ID0gKEEuZHR5cGUgPT0gImludDgiKTsKICAgIGhpcGJsYXNMdEhhbmRsZV90IGg7IENLKGhpcGJsYXNMdENyZWF0ZSgmaCkpOwoKICAgIHN0ZDo6dmVjdG9yPGNoYXI+IEFob3N0LCBCaG9zdDsKICAgIGlmIChBLm1vZGUgPT0gImdyaWQiKSB7CiAgICAgICAgQWhvc3QgPSByZWFkZmlsZShBLmFmaWxlLmNfc3RyKCkpOwogICAgICAgIEJob3N0ID0gcmVhZGZpbGUoQS5iZmlsZS5jX3N0cigpKTsKICAgIH0gZWxzZSB7IC8vIHNjYW46IERlYy1wcm9iZSBmaWxsIHBhdHRlcm4KICAgICAgICBBaG9zdC5yZXNpemUoKHNpemVfdClNICogSyAqIGViKTsgQmhvc3QucmVzaXplKChzaXplX3QpSyAqIE4gKiBlYik7CiAgICAgICAgZm9yIChzaXplX3QgaSA9IDA7IGkgPCAoc2l6ZV90KU0gKiBLOyBpKyspIHsKICAgICAgICAgICAgZmxvYXQgdiA9ICgoaW50KShpICUgNykgLSAzKSAqIDAuMjVmOwogICAgICAgICAgICBpZiAoQS5kdHlwZSA9PSAiZnAxNiIpIHsgX19oYWxmIGh2ID0gX19mbG9hdDJoYWxmKHYpOyBtZW1jcHkoJkFob3N0W2kgKiAyXSwgJmh2LCAyKTsgfQogICAgICAgICAgICBlbHNlIGlmIChBLmR0eXBlID09ICJmcDMyIikgbWVtY3B5KCZBaG9zdFtpICogNF0sICZ2LCA0KTsKICAgICAgICAgICAgZWxzZSB7IF9faGlwX2ZwOF9lNG0zIGh2KHYpOyBBaG9zdFtpXSA9ICooY2hhciopJmh2OyB9CiAgICAgICAgfQogICAgICAgIGZvciAoc2l6ZV90IGkgPSAwOyBpIDwgKHNpemVfdClLICogTjsgaSsrKSB7CiAgICAgICAgICAgIGZsb2F0IHYgPSAoKGludCkoaSAlIDUpIC0gMikgKiAwLjI1ZjsKICAgICAgICAgICAgaWYgKEEuZHR5cGUgPT0gImZwMTYiKSB7IF9faGFsZiBodiA9IF9fZmxvYXQyaGFsZih2KTsgbWVtY3B5KCZCaG9zdFtpICogMl0sICZodiwgMik7IH0KICAgICAgICAgICAgZWxzZSBpZiAoQS5kdHlwZSA9PSAiZnAzMiIpIG1lbWNweSgmQmhvc3RbaSAqIDRdLCAmdiwgNCk7CiAgICAgICAgICAgIGVsc2UgeyBfX2hpcF9mcDhfZTRtMyBodih2KTsgQmhvc3RbaV0gPSAqKGNoYXIqKSZodjsgfQogICAgICAgIH0KICAgIH0KICAgIHZvaWQgKmRBLCAqZEIsICpkQywgKmRzYSA9IG51bGxwdHIsICpkc2IgPSBudWxscHRyOwogICAgQ0soaGlwTWFsbG9jKCZkQSwgQWhvc3Quc2l6ZSgpKSk7IENLKGhpcE1hbGxvYygmZEIsIEJob3N0LnNpemUoKSkpOwogICAgQ0soaGlwTWVtY3B5KGRBLCBBaG9zdC5kYXRhKCksIEFob3N0LnNpemUoKSwgaGlwTWVtY3B5SG9zdFRvRGV2aWNlKSk7CiAgICBDSyhoaXBNZW1jcHkoZEIsIEJob3N0LmRhdGEoKSwgQmhvc3Quc2l6ZSgpLCBoaXBNZW1jcHlIb3N0VG9EZXZpY2UpKTsKICAgIGhpcERhdGFUeXBlIGN0eXBlID0gaXNpbnQ4ID8gSElQX1JfMzJJIDogSElQX1JfMzJGOwogICAgc2l6ZV90IGNiID0gaXNpbnQ4ID8gNCA6IDQ7CiAgICBDSyhoaXBNYWxsb2MoJmRDLCAoc2l6ZV90KU0gKiBOICogY2IpKTsKCiAgICBoaXBibGFzTHRNYXRtdWxEZXNjX3QgZGVzYzsKICAgIGhpcGJsYXNDb21wdXRlVHlwZV90IGNvbXAgPSBpc2ludDggPyBISVBCTEFTX0NPTVBVVEVfMzJJIDogSElQQkxBU19DT01QVVRFXzMyRjsKICAgIGhpcERhdGFUeXBlIHNjYWxlX3QgPSBpc2ludDggPyBISVBfUl8zMkkgOiBISVBfUl8zMkY7CiAgICBDSyhoaXBibGFzTHRNYXRtdWxEZXNjQ3JlYXRlKCZkZXNjLCBjb21wLCBzY2FsZV90KSk7CiAgICBoaXBibGFzT3BlcmF0aW9uX3Qgb3BhLCBvcGI7CiAgICBoaXBibGFzTHRNYXRyaXhMYXlvdXRfdCBsQSwgbEIsIGxDOwogICAgaWYgKEEubW9kZSA9PSAiZ3JpZCIpIHsKICAgICAgICBvcGEgPSBISVBCTEFTX09QX1Q7IG9wYiA9IEhJUEJMQVNfT1BfVDsKICAgICAgICBDSyhoaXBibGFzTHRNYXRyaXhMYXlvdXRDcmVhdGUoJmxBLCBkdCwgSywgTSwgSykpOwogICAgICAgIENLKGhpcGJsYXNMdE1hdHJpeExheW91dENyZWF0ZSgmbEIsIGR0LCBOLCBLLCBOKSk7CiAgICAgICAgQ0soaGlwYmxhc0x0TWF0cml4TGF5b3V0Q3JlYXRlKCZsQywgY3R5cGUsIE0sIE4sIE0pKTsKICAgIH0gZWxzZSB7CiAgICAgICAgb3BhID0gKEEudGEgPT0gJ1QnKSA/IEhJUEJMQVNfT1BfVCA6IEhJUEJMQVNfT1BfTjsKICAgICAgICBvcGIgPSAoQS50YiA9PSAnVCcpID8gSElQQkxBU19PUF9UIDogSElQQkxBU19PUF9OOwogICAgICAgIGludDY0X3QgckEgPSAoQS50YSA9PSAnVCcpID8gSyA6IE0sIGNBID0gKEEudGEgPT0gJ1QnKSA/IE0gOiBLOwogICAgICAgIGludDY0X3QgckIgPSAoQS50YiA9PSAnVCcpID8gTiA6IEssIGNCID0gKEEudGIgPT0gJ1QnKSA/IEsgOiBOOwogICAgICAgIENLKGhpcGJsYXNMdE1hdHJpeExheW91dENyZWF0ZSgmbEEsIGR0LCByQSwgY0EsIHJBKSk7CiAgICAgICAgQ0soaGlwYmxhc0x0TWF0cml4TGF5b3V0Q3JlYXRlKCZsQiwgZHQsIHJCLCBjQiwgckIpKTsKICAgICAgICBDSyhoaXBibGFzTHRNYXRyaXhMYXlvdXRDcmVhdGUoJmxDLCBjdHlwZSwgTSwgTiwgTSkpOwogICAgfQogICAgQ0soaGlwYmxhc0x0TWF0bXVsRGVzY1NldEF0dHJpYnV0ZShkZXNjLCBISVBCTEFTTFRfTUFUTVVMX0RFU0NfVFJBTlNBLCAmb3BhLCBzaXplb2Yob3BhKSkpOwogICAgQ0soaGlwYmxhc0x0TWF0bXVsRGVzY1NldEF0dHJpYnV0ZShkZXNjLCBISVBCTEFTTFRfTUFUTVVMX0RFU0NfVFJBTlNCLCAmb3BiLCBzaXplb2Yob3BiKSkpOwogICAgaWYgKGlzZnA4KSB7CiAgICAgICAgQ0soaGlwTWFsbG9jKCZkc2EsIDQpKTsgQ0soaGlwTWFsbG9jKCZkc2IsIDQpKTsKICAgICAgICBmbG9hdCBzYSA9IEEuYXNjYWxlLCBzYiA9IEEuYnNjYWxlOwogICAgICAgIENLKGhpcE1lbWNweShkc2EsICZzYSwgNCwgaGlwTWVtY3B5SG9zdFRvRGV2aWNlKSk7CiAgICAgICAgQ0soaGlwTWVtY3B5KGRzYiwgJnNiLCA0LCBoaXBNZW1jcHlIb3N0VG9EZXZpY2UpKTsKICAgICAgICBhdXRvIHMxID0gaGlwYmxhc0x0TWF0bXVsRGVzY1NldEF0dHJpYnV0ZShkZXNjLCBISVBCTEFTTFRfTUFUTVVMX0RFU0NfQV9TQ0FMRV9QT0lOVEVSLCAmZHNhLCBzaXplb2Yodm9pZCopKTsKICAgICAgICBhdXRvIHMyID0gaGlwYmxhc0x0TWF0bXVsRGVzY1NldEF0dHJpYnV0ZShkZXNjLCBISVBCTEFTTFRfTUFUTVVMX0RFU0NfQl9TQ0FMRV9QT0lOVEVSLCAmZHNiLCBzaXplb2Yodm9pZCopKTsKICAgICAgICBwcmludGYoIkZQOCBzY2FsZSBhdHRycyBzdGF0dXM6ICVkICVkXG4iLCAoaW50KXMxLCAoaW50KXMyKTsKICAgIH0KICAgIGhpcGJsYXNMdE1hdG11bFByZWZlcmVuY2VfdCBwcmVmOwogICAgQ0soaGlwYmxhc0x0TWF0bXVsUHJlZmVyZW5jZUNyZWF0ZSgmcHJlZikpOwogICAgc2l6ZV90IG1heHdzID0gMjU2dWxsICogMTAyNCAqIDEwMjQ7CiAgICBDSyhoaXBibGFzTHRNYXRtdWxQcmVmZXJlbmNlU2V0QXR0cmlidXRlKHByZWYsIEhJUEJMQVNMVF9NQVRNVUxfUFJFRl9NQVhfV09SS1NQQUNFX0JZVEVTLCAmbWF4d3MsIHNpemVvZihtYXh3cykpKTsKICAgIGNvbnN0IGludCBNQVhBTEdPID0gMjQ7CiAgICBzdGQ6OnZlY3RvcjxoaXBibGFzTHRNYXRtdWxIZXVyaXN0aWNSZXN1bHRfdD4gcmVzKE1BWEFMR08pOwogICAgaW50IGNudCA9IDA7CiAgICBhdXRvIGhzID0gaGlwYmxhc0x0TWF0bXVsQWxnb0dldEhldXJpc3RpYyhoLCBkZXNjLCBsQSwgbEIsIGxDLCBsQywgcHJlZiwgTUFYQUxHTywgcmVzLmRhdGEoKSwgJmNudCk7CiAgICBpZiAoaHMgIT0gSElQQkxBU19TVEFUVVNfU1VDQ0VTUyB8fCBjbnQgPT0gMCkgewogICAgICAgIHByaW50ZigiUkVTVUxUIG1vZGU9JXMgZHR5cGU9JXMgdGY9LTEgaGV1cl9zdGF0dXM9JWQgY250PSVkXG4iLCBBLm1vZGUuY19zdHIoKSwgQS5kdHlwZS5jX3N0cigpLCAoaW50KWhzLCBjbnQpOwogICAgICAgIHJldHVybiAwOwogICAgfQogICAgcHJpbnRmKCJIRVVSSVNUSUMgYWxnb3M9JWRcbiIsIGNudCk7CiAgICBmbG9hdCBhbHBoYV9mID0gMS4wZiwgYmV0YV9mID0gMC4wZjsKICAgIGludCBhbHBoYV9pID0gMSwgYmV0YV9pID0gMDsKICAgIGNvbnN0IHZvaWQqIGFscGhhID0gaXNpbnQ4ID8gKGNvbnN0IHZvaWQqKSZhbHBoYV9pIDogKGNvbnN0IHZvaWQqKSZhbHBoYV9mOwogICAgY29uc3Qgdm9pZCogYmV0YSA9IGlzaW50OCA/IChjb25zdCB2b2lkKikmYmV0YV9pIDogKGNvbnN0IHZvaWQqKSZiZXRhX2Y7CgogICAgaWYgKEEubGlzdF9hbGdvcykgewogICAgICAgIGZvciAoaW50IGkgPSAwOyBpIDwgY250OyBpKyspIHsKICAgICAgICAgICAgYm9vbCBvayA9IGZhbHNlOwogICAgICAgICAgICBkb3VibGUgdGYgPSB0aW1lZF9sdChoLCBkZXNjLCBsQSwgbEIsIGxDLCBhbHBoYSwgZEEsIGRCLCBiZXRhLCBkQywgcmVzW2ldLCBNLCBOLCBLLCAxMCwgJm9rKTsKICAgICAgICAgICAgcHJpbnRmKCJBTEdPICVkIHN0YXR1cz0lcyB0Zj0lLjNmIHdzPSV6dVxuIiwgaSwgb2sgPyAib2siIDogIkZBSUwiLCBvayA/IHRmIDogLXRmLCByZXNbaV0ud29ya3NwYWNlU2l6ZSk7CiAgICAgICAgfQogICAgICAgIHJldHVybiAwOwogICAgfQogICAgaW50IGlkeCA9IEEuYWxnb19pbmRleDsKICAgIGlmIChpZHggPCAwIHx8IGlkeCA+PSBjbnQpIGlkeCA9IDA7CiAgICBib29sIG9rID0gZmFsc2U7CiAgICBkb3VibGUgdGYgPSB0aW1lZF9sdChoLCBkZXNjLCBsQSwgbEIsIGxDLCBhbHBoYSwgZEEsIGRCLCBiZXRhLCBkQywgcmVzW2lkeF0sIE0sIE4sIEssIEEucmVwcywgJm9rKTsKICAgIGlmICghb2spIHsgcHJpbnRmKCJSRVNVTFQgbW9kZT0lcyBkdHlwZT0lcyB0Zj0tMSBtYXRtdWxfZmFpbF9jb2RlPSUuMGZcbiIsIEEubW9kZS5jX3N0cigpLCBBLmR0eXBlLmNfc3RyKCksIC10Zik7IHJldHVybiAwOyB9CiAgICBzdGQ6OnZlY3RvcjxjaGFyPiBDKChzaXplX3QpTSAqIE4gKiBjYik7CiAgICBDSyhoaXBNZW1jcHkoQy5kYXRhKCksIGRDLCBDLnNpemUoKSwgaGlwTWVtY3B5RGV2aWNlVG9Ib3N0KSk7CiAgICBpZiAoQS5tb2RlID09ICJncmlkIikgd3JpdGVmaWxlKEEuY2ZpbGUuY19zdHIoKSwgQy5kYXRhKCksIEMuc2l6ZSgpKTsKICAgIHByaW50ZigiUkVTVUxUIG1vZGU9JXMgZHR5cGU9JXMgdGY9JS4zZiBhbGdvX2lkeD0lZFxuIiwgQS5tb2RlLmNfc3RyKCksIEEuZHR5cGUuY19zdHIoKSwgdGYsIGlkeCk7CiAgICByZXR1cm4gMDsKfQo=").decode()
open(OUT + "/gemm_probe1010.cpp", "w").write(src)
hb("compiling gemm_probe1010 for gfx1010 ...")
r = run(f"/opt/rocm/bin/hipcc -O3 --offload-arch=gfx1010 {OUT}/gemm_probe1010.cpp "
        f"-o {OUT}/probe1010 -I/opt/rocm/include -L{LT_LIBDIR} -L/opt/rocm/lib "
        f"-lhipblaslt -lhipblas -Wl,-rpath,{LT_LIBDIR}:{RB_LIBDIR}:/opt/rocm/lib 2>&1 | tail -20")
hb("compile output: " + (r.stdout.strip() or "(clean)"))
if not os.path.exists(OUT + "/probe1010"):
    hb("COMPILE FAILED - stopping this session"); activity("5700 XT native session - compile failed", "done"); sys.exit(1)

r = run("rocm-smi --showclocks --showpower 2>/dev/null | grep -E 'sclk|Average Graphics' | head -6")
hb("clocks at start: " + " | ".join(r.stdout.strip().splitlines()))

A = np.load(OUT + "/A2048.npy"); B = np.load(OUT + "/B2048.npy")
CREF = np.load(OUT + "/Cref2048.npy")
M = N = K = 2048
CREF_NORM = float(np.sqrt(np.sum(CREF ** 2)))
def err_of(C):
    return float(np.sqrt(np.sum((C - CREF) ** 2)) / CREF_NORM)
def save(name, arr):
    arr.tofile(f"{OPS}/{name}")
    return f"{OPS}/{name}"

save("A_fp16.bin", A.astype(np.float16)); save("B_fp16.bin", B.astype(np.float16))
def to_bf16(x):
    u = x.astype(np.float32).view(np.uint32)
    lsb = (u >> 16) & 1
    return ((u + 0x7FFF + lsb) >> 16).astype(np.uint16)
save("A_bf16.bin", to_bf16(A)); save("B_bf16.bin", to_bf16(B))
save("A_fp32.bin", A.astype(np.float32)); save("B_fp32.bin", B.astype(np.float32))
save("A_fp64.bin", A); save("B_fp64.bin", B)
def int8_codes(x):
    s = float(np.max(np.abs(x))) / 127.0
    return np.clip(np.round(x / s), -127, 127).astype(np.int8), s
A_i8, sA8 = int8_codes(A); B_i8, sB8 = int8_codes(B)
save("A_int8.bin", A_i8); save("B_int8.bin", B_i8)
hb(f"int8 scales: sA={sA8:.6e} sB={sB8:.6e}")

def fp8_encode(x, e, m, semantics):
    layout = {"name": "enc", "exponent": e, "mantissa": m}
    layout.update(semantics)
    maxfin = fs.max_finite(layout)
    s = float(np.max(np.abs(x))) / maxfin
    q = fs._quantize_array(x / s, layout)
    table = {}
    p = fs._params(layout)
    for byte in range(256):
        sign = -1.0 if (byte >> (e + m)) & 1 else 1.0
        field = (byte >> m) & ((1 << e) - 1)
        mant = byte & ((1 << m) - 1)
        if p["top_field"] == "reserved" and field == (1 << e) - 1:
            val = float("inf") if mant == 0 else float("nan")
        elif p["top_field"] == "fn" and field == (1 << e) - 1 and mant == (1 << m) - 1:
            val = float("nan")
        elif field == 0:
            val = sign * mant * 2.0 ** (1 - p["bias"] - m)
        else:
            val = sign * (1.0 + mant / 2.0 ** m) * 2.0 ** (field - p["bias"])
        if val == val and abs(val) != float("inf"):
            table[round(val, 12)] = byte
    keys = np.array(sorted(table.keys()))
    vals = np.array([table[k] for k in keys], dtype=np.uint8)
    idx = np.searchsorted(keys, np.round(q, 12))
    idx = np.clip(idx, 0, len(keys) - 1)
    chk = keys[idx[:1000]] - q[:1000]
    assert np.max(np.abs(chk)) < 1e-9, f"fp8 encode mismatch {np.max(np.abs(chk))}"
    return vals[idx].astype(np.uint8), s

A_e43, sA43 = fp8_encode(A, 4, 3, {"overflow": "clamp", "top_field": "fn"})
B_e43, sB43 = fp8_encode(B, 4, 3, {"overflow": "clamp", "top_field": "fn"})
save("A_fp8e4m3.bin", A_e43); save("B_fp8e4m3.bin", B_e43)
A_e52, sA52 = fp8_encode(A, 5, 2, {})
B_e52, sB52 = fp8_encode(B, 5, 2, {})
save("A_fp8e5m2.bin", A_e52); save("B_fp8e5m2.bin", B_e52)
hb(f"fp8 scales: e4m3 sA={sA43:.6e} sB={sB43:.6e}; e5m2 sA={sA52:.6e} sB={sB52:.6e}")

PROBE = OUT + "/probe1010"
ENV = f"LD_LIBRARY_PATH={LDPATH} "
def probe(args):
    r = run(ENV + PROBE + " --arch gfx1010 " + args)
    out = r.stdout + r.stderr
    tf = None
    for line in out.splitlines():
        if line.startswith("RESULT"):
            for tok in line.split():
                if tok.startswith("tf="):
                    try: tf = float(tok[3:])
                    except ValueError: pass
    return out, tf, r.returncode

def read_c(path, dtype):
    raw = np.fromfile(path, dtype=dtype)
    return raw.reshape(N, M).T.astype(np.float64)

cells = []
def cell(name, route, args, cfile, cdtype, post=None):
    activity(f"{name} - {route}", "running")
    if cfile and os.path.exists(cfile):
        os.remove(cfile)
    out, tf, rc = probe(args)
    err = None
    if cfile and os.path.exists(cfile):
        C = read_c(cfile, cdtype)
        if post is not None:
            C = post(C)
        err = err_of(C)
    resline = next((l for l in out.splitlines() if l.startswith("RESULT")), "")
    cells.append({"type": name, "route": route, "tf": tf, "err": err, "rc": rc, "result": resline})
    hb(f"CELL {name} [{route}] tf={tf} err={err} rc={rc} :: {resline}")
    for line in out.splitlines():
        if line.startswith(("DEVICE", "USING", "HEURISTIC", "FP8 scale", "TF32", "FATAL")):
            hb("  " + line)
    return tf

def lt_then_hgrid(name, dtype, afile, bfile, cfile, post=None):
    """hipblasLt grid first; if it refuses/fails, hipblas hgrid (rocBLAS)."""
    tf = cell(name, f"native hipblasLt-1010 grid ({dtype})",
              f"--mode grid --dtype {dtype} --a {OPS}/{afile} --b {OPS}/{bfile} --c {cfile} --reps 20",
              cfile, np.int32 if dtype == "int8" else np.float32, post=post)
    if tf is None or tf < 0:
        hb(f"{name}: hipblasLt route produced no number - falling back to hipblas hgrid (rocBLAS-1010)")
        cell(name + " [hgrid]", f"native hipblas/rocBLAS-1010 GemmEx ({dtype})",
             f"--mode hgrid --dtype {dtype} --a {OPS}/{afile} --b {OPS}/{bfile} --c {cfile} --reps 20",
             cfile, np.int32 if dtype == "int8" else np.float32, post=post)

C16 = EMU + "/C_fp16.bin"; CB16 = EMU + "/C_bf16.bin"; C32 = EMU + "/C_fp32.bin"
C64 = EMU + "/C_fp64.bin"; CI8 = EMU + "/C_int8.bin"
CE43 = EMU + "/C_fp8e4m3.bin"; CE52 = EMU + "/C_fp8e5m2.bin"; CTF = EMU + "/C_tf32.bin"

lt_then_hgrid("fp16", "fp16", "A_fp16.bin", "B_fp16.bin", C16)
lt_then_hgrid("bf16", "bf16", "A_bf16.bin", "B_bf16.bin", CB16)
lt_then_hgrid("fp32", "fp32", "A_fp32.bin", "B_fp32.bin", C32)
cell("fp64", "native rocBLAS-1010 dgemm (hipblas frontend)",
     f"--mode dgemm --a {OPS}/A_fp64.bin --b {OPS}/B_fp64.bin --c {C64} --reps 10", C64, np.float64)
cell("tf32", "rocBLAS-1010 GemmEx TF32 math mode",
     f"--mode tf32 --a {OPS}/A_fp32.bin --b {OPS}/B_fp32.bin --c {CTF} --reps 20", CTF, np.float32)
lt_then_hgrid("int8", "int8", "A_int8.bin", "B_int8.bin", CI8, post=lambda C: C * (sA8 * sB8))
cell("fp8_e4m3", "native hipblasLt-1010 fp8 attempt (per-tensor scales)",
     f"--mode grid --dtype fp8e4m3 --a {OPS}/A_fp8e4m3.bin --b {OPS}/B_fp8e4m3.bin --c {CE43} --reps 20 --ascale {sA43} --bscale {sB43}",
     CE43, np.float32)
cell("fp8_e5m2", "native hipblasLt-1010 fp8 attempt (per-tensor scales)",
     f"--mode grid --dtype fp8e5m2 --a {OPS}/A_fp8e5m2.bin --b {OPS}/B_fp8e5m2.bin --c {CE52} --reps 20 --ascale {sA52} --bscale {sB52}",
     CE52, np.float32)

# complex natives via rocBLAS-1010
A_c = (A + 1j * B).astype(np.complex128); B_c = (B + 1j * A).astype(np.complex128)
CREF_C = A_c @ B_c
CNORM = float(np.sqrt(np.sum(np.abs(CREF_C) ** 2)))
def cell_complex(name, mode, Af_c, Bf_c, dtype):
    activity(f"{name} - native rocBLAS-1010 {mode}", "running")
    pa = f"{EMU}/Ac.bin"; pb = f"{EMU}/Bc.bin"; pc = f"{EMU}/Cc.bin"
    if os.path.exists(pc): os.remove(pc)
    Af_c.astype(dtype).tofile(pa); Bf_c.astype(dtype).tofile(pb)
    out, tf, rc = probe(f"--mode {mode} --a {pa} --b {pb} --c {pc} --reps 10")
    err = None
    if os.path.exists(pc):
        raw = np.fromfile(pc, dtype=dtype)
        C = raw.reshape(N, M).T.astype(np.complex128)
        err = float(np.sqrt(np.sum(np.abs(C - CREF_C) ** 2)) / CNORM)
    resline = next((l for l in out.splitlines() if l.startswith("RESULT")), "")
    cells.append({"type": name, "route": f"native rocBLAS-1010 {mode}", "tf": tf, "err": err, "rc": rc, "result": resline})
    hb(f"CELL {name} [rocBLAS-1010 {mode}] tf={tf} err={err} rc={rc} :: {resline}")

cell_complex("complex_fp32", "cgemm", A_c, B_c, np.complex64)
cell_complex("complex_fp64", "zgemm", A_c, B_c, np.complex128)

r = run("rocm-smi --showclocks --showpower 2>/dev/null | grep -E 'sclk|Average Graphics' | head -6")
hb("clocks at end: " + " | ".join(r.stdout.strip().splitlines()))
json.dump(cells, open(OUT + "/cells_job06.json", "w"), indent=1)
activity("5700 XT native session complete", "done")
hb(f"cells_job06.json written ({len(cells)} entries); JOB6 DONE")
