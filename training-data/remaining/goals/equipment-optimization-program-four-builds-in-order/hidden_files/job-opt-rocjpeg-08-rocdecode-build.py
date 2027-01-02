#!/usr/bin/env python3
# rocJPEG/rocDecode job 08: rocDecode configure + build + install.
# Side prefix ~/rocdecode-install; GPU_TARGETS gfx1201;gfx1010 attempted;
# first verbatim error captured on any failure. Stock /opt/rocm untouched.
import os, subprocess, time
os.environ.setdefault("OMP_NUM_THREADS", "8")
try: os.nice(10)
except Exception: pass
def out(s=""): print(s, flush=True)
def hb(s): print(f"[hb] {s}", flush=True)
def run(cmd, timeout=300):
    try:
        r = subprocess.run("set -o pipefail; " + cmd, shell=True, capture_output=True, text=True, timeout=timeout, executable="/bin/bash")
        return r.returncode, ((r.stdout or "") + (r.stderr or "")).strip()
    except Exception as ex:
        return -9, f"ERR {ex}"
import base64
try:
    open('~/joe-link/opt-rocjpeg-phases.json', 'wb').write(base64.b64decode('eyJoZWFkbGluZSI6ICJyb2NKUEVHIC8gcm9jRGVjb2RlIFx1MjAxNCB0aGUgQnVpbGQgNSBzd2VlcCdzIHR3byBOT1QgSU5TVEFMTEVEIGNlbGxzOiBubyBoZWFkZXJzIGFuZCBubyAuc28gaW4gL29wdC9yb2NtLCBhbmQgbm8gc291cmNlIHByb2plY3QgYW55d2hlcmUgb24gdGhlIGJveCAoYm90aCBhcmUgc3RhbmRhbG9uZSBST0NtIHJlcG9zLCBub3QgcGFydCBvZiB0aGUgcGlubmVkIHJvY20tbGlicmFyaWVzIG1vbm9yZXBvKS4gVGhpcyBzZXJpZXM6IHNvdXJjZSByZWNvbiwgdGhlbiBmcm9tLXNvdXJjZSBidWlsZCBhdHRlbXB0cyBmb3IgZ2Z4MTIwMSArIGdmeDEwMTAsIGxvYWQgKyBncmFkZSB3aGF0ZXZlciBidWlsZHMuIFJlY29yZDogcmVjb3JkLXJvY2pwZWctcm9jZGVjb2RlLWJ1aWxkcy5tZC4iLCAiaXRlbXMiOiBbeyJuYW1lIjogIlNvdXJjZSByZWNvbjogYXJlIHJvY0pQRUcgLyByb2NEZWNvZGUgc291cmNlcyBpbiB0aGUgcGlubmVkIHJvY20tbGlicmFyaWVzIHRyZWUgb3IgYW55d2hlcmUgb24gdGhlIGJveCBcdTIwMTQgYW5kIHdoYXQgYmxvY2tlZCB0aGVtIGluIHRoZSBCdWlsZCA1IHN3ZWVwIiwgIm5vdGUiOiAiRE9ORSBcdTIwMTQgcGlubmVkIHRyZWUgQCBhODM0Zjk2MDogMjUgcHJvamVjdHMsIG5laXRoZXIgcm9jSlBFRyBub3Igcm9jRGVjb2RlIGFtb25nIHRoZW0gKGdyZXAgcmM9MSk7IG5vIHN0YW5kYWxvbmUgY2xvbmUgaW4gfi9zcmM7IGZpbmQgL29wdC9yb2NtIC1pbmFtZSAnKnJvY2pwZWcqJy8nKnJvY2RlY29kZSonIGVtcHR5LCBubyBpbmNsdWRlIGRpciwgbm8gLnNvIChCdWlsZCA1IHN3ZWVwIHJlY29yZCBcdTAwYTcxL1x1MDBhNzMsIHJlLXZlcmlmaWVkIGJ5IHByb2JlIGpvYiBvcHQtcm9janBlZ3RhYi1wcm9iZSwgRGVjIDE0KS4gQmxvY2tlcjogYm90aCBsaWJyYXJpZXMgbGl2ZSB1cHN0cmVhbSBhcyBzdGFuZGFsb25lIFJPQ20gcmVwb3Mgb3V0c2lkZSB0aGUgbW9ub3JlcG8gXHUyMDE0IHNvdXJjZXMgbXVzdCBiZSBmZXRjaGVkIGJlZm9yZSBhbnkgYnVpbGQgY2FuIHN0YXJ0LiIsICJzdGF0ZSI6ICJkb25lIn0sIHsibmFtZSI6ICJyb2NKUEVHIGJ1aWxkIGF0dGVtcHQ6IGZyb20tc291cmNlLCBHUFVfVEFSR0VUUyBnZngxMjAxICsgZ2Z4MTAxMCwgc2lkZSBwcmVmaXgsIHN0b2NrIC9vcHQvcm9jbSB1bnRvdWNoZWQiLCAibm90ZSI6ICJET05FIFx1MjAxNCBDRkcvQlVJTEQvSU5TVEFMTCBhbGwgUkM9MCAoOS85IHRhcmdldHMpLCBsaWJyb2NqcGVnLnNvLjEuNC4wIGluIH4vcm9janBlZy1pbnN0YWxsICg0LjkgTUIpLCBjb2RlIG9iamVjdHMgZm9yIGdmeDEyMDEgQU5EIGdmeDEwMTAgaW4gdGhlIC5zbzsgc3RvY2sgL29wdC9yb2NtIHZlcmlmaWVkIHVudG91Y2hlZC4gRGVwczogbGlidmEtZGV2IDIuMjAuMCAoQU1EIGxpYnZhLWFtZGdwdS1kZXYgaGFzIG5vIGNhbmRpZGF0ZSBvbiB0aGlzIGJveCkgKyBmZm1wZWcgNi4xLjEsIHBlciB1cHN0cmVhbSBSRUFETUVzLiIsICJzdGF0ZSI6ICJkb25lIn0sIHsibmFtZSI6ICJyb2NKUEVHIGxvYWQgKyBncmFkZTogZGxvcGVuIHByb2JlIHBlciBjaGlwIChjYXJkIG5hbWUtYXNzZXJ0ZWQpICsgYSByZWFsIEpQRUcgZGVjb2RlIGdyYWRlZCBhZ2FpbnN0IGEgQ1BVIHJlZmVyZW5jZSIsICJub3RlIjogIkRPTkUgXHUyMDE0IExPQUQgUEFTUyBib3RoIGNhcmRzOiBkbG9wZW4gT0ssIHJvY0pwZWdDcmVhdGUoSEFSRFdBUkUpIHJjPTAgb24gZ2Z4MTIwMSBhbmQgZ2Z4MTAxMCAoSFlCUklEIGJhY2tlbmQgcmV0dXJucyAtMTIgb24gYm90aCkuIEdSQURFIFBBU1MgYm90aCBjYXJkcyBvbiB0aGUgZGVjb2RlcidzIG5hdGl2ZSBZVVYgb3V0cHV0OiAzIGltYWdlcyAoc3ludGhldGljIDQ6NDo0ICsgNDoyOjAsIHJlcG8gcGhvdG8gMzg0MHgyMTYwIDQ6MjowKSB4IDMgcGxhbmVzLCBtYXggYWJzIGRpZmYgPSAxIChJRENUIHJvdW5kaW5nKSwgbWVhbiA8PSAwLjAyNCwgOTcuNi05OS40JSBzYW1wbGVzIGJ5dGUtZXhhY3QgdnMgZmZtcGVnIHNvZnR3YXJlIGRlY29kZTsgYm90aCBjYXJkcyBieXRlLWlkZW50aWNhbCB0byBlYWNoIG90aGVyLiBUaGUgb3B0aW9uYWwgUk9DSlBFR19PVVRQVVRfUkdCIGNvbnZlcnNpb24gcGF0aCBkZXZpYXRlcyBmcm9tIGxpYmpwZWcncyBjb252ZXJzaW9uIChtZWFuIDQuNC0xMC4yIGJ5IGltYWdlKSBcdTIwMTQgYSBjb252ZXJzaW9uLWNvZWZmaWNpZW50IGRpZmZlcmVuY2UsIG1lYXN1cmVkIGFuZCByZWNvcmRlZDsgdGhlIGRlY29kZSBjb3JlIGl0c2VsZiBpcyBleGFjdC4iLCAic3RhdGUiOiAiZG9uZSJ9LCB7Im5hbWUiOiAicm9jRGVjb2RlIGJ1aWxkIGF0dGVtcHQ6IGZyb20tc291cmNlLCBHUFVfVEFSR0VUUyBnZngxMjAxICsgZ2Z4MTAxMCwgc2lkZSBwcmVmaXgsIHN0b2NrIC9vcHQvcm9jbSB1bnRvdWNoZWQiLCAibm90ZSI6ICJSVU5OSU5HIFx1MjAxNCBzb3VyY2VzIGNsb25lZCBAIHJvY20tNy4yLjQgKDNkYTc0NzIpOyBkZXBzIGluIChsaWJ2YS1kZXYsIGZmbXBlZyArIGxpYmF2IGRldiBmb3Igc2FtcGxlcy9yZWZlcmVuY2UpLiBDb25maWd1cmluZyByb2NEZWNvZGUgZm9yIGdmeDEyMDE7Z2Z4MTAxMCBpbnRvIH4vcm9jZGVjb2RlLWluc3RhbGwuIiwgInN0YXRlIjogInJ1bm5pbmcifSwgeyJuYW1lIjogInJvY0RlY29kZSBsb2FkICsgZ3JhZGU6IGRsb3BlbiBwcm9iZSBwZXIgY2hpcCAoY2FyZCBuYW1lLWFzc2VydGVkKSArIGEgcmVhbCB2aWRlbyBkZWNvZGUgZ3JhZGVkIGFnYWluc3QgYSBDUFUgcmVmZXJlbmNlIiwgIm5vdGUiOiAiTm90IHN0YXJ0ZWQgXHUyMDE0IHJ1bnMgb25seSBvbiB3aGF0ZXZlciB0aGUgYnVpbGQgYXR0ZW1wdCBwcm9kdWNlcy4iLCAic3RhdGUiOiAicGVuZGluZyJ9LCB7Im5hbWUiOiAiVmVyZGljdCByZWNvcmQ6IHBlci1saWJyYXJ5LCBwZXItY2hpcCB2ZXJkaWN0cyB3cml0dGVuIHRvIHJlY29yZC1yb2NqcGVnLXJvY2RlY29kZS1idWlsZHMubWQgYW5kIHJlcG9ydGVkIHRvIENvcnkiLCAibm90ZSI6ICJOb3Qgc3RhcnRlZC4iLCAic3RhdGUiOiAicGVuZGluZyJ9XSwgInVwZGF0ZWQiOiAiMjAyNi0xMi0xNFQxOTo1MTo0NSJ9'))
    print('phases box copy updated: rocJPEG done, rocDecode running', flush=True)
except Exception as ex:
    print(f'phases write failed: {ex}', flush=True)
SRC = "~/src/rocDecode"; BLD = "~/rocdecode-build"; PFX = "~/rocdecode-install"
LOG = "~/rocdecode-build.log"
hb("rocDecode configure")
rc, o = run(f"rm -rf {BLD} {PFX}; cmake -S {SRC} -B {BLD} -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX={PFX} -DGPU_TARGETS='gfx1201;gfx1010' -DCMAKE_PREFIX_PATH=/opt/rocm > {LOG}.cfg 2>&1", timeout=900)
out(f"CFG_RC={rc}")
rc2, o = run(f"tail -20 {LOG}.cfg")
out("== configure tail ==\n" + o)
if rc != 0:
    rc2, o = run(f"grep -n -iE 'error|fatal' {LOG}.cfg | head -10")
    out("== configure errors ==\n" + o)
    out("[done] rocjpeg-08 CFG_FAILED")
    raise SystemExit
hb("rocDecode build (background inside job, heartbeat poll)")
run(f"rm -f {LOG}.done; nohup bash -c 'cmake --build {BLD} -j8 > {LOG} 2>&1; echo BUILD_RC=$? > {LOG}.done' >/dev/null 2>&1 &")
t0 = time.time(); last = ""
while time.time() - t0 < 4200:
    rc, o = run(f"cat {LOG}.done 2>/dev/null || echo RUNNING; grep -oE '\\[ *[0-9]+/[0-9]+\\]' {LOG} 2>/dev/null | tail -1; grep -c 'error:' {LOG} 2>/dev/null")
    if "BUILD_RC=" in o:
        out("build finished: " + o.replace("\n", " | "))
        break
    cur = o.replace("\n", " | ")
    if cur != last: hb("build progress: " + cur); last = cur
    time.sleep(45)
else:
    out("BUILD STILL RUNNING after 4200s — log tail:")
    rc, o = run(f"tail -5 {LOG}")
    out(o)
    out("[done] rocjpeg-08 BUILD_TIMEOUT")
    raise SystemExit
rc, o = run(f"cat {LOG}.done")
if "BUILD_RC=0" not in o:
    rc, o = run(f"n=$(grep -n -m1 'error:' {LOG} | cut -d: -f1); if [ -n \"$n\" ]; then sed -n \"$((n>25?n-25:1)),$((n+5))p\" {LOG}; fi; grep -E 'FAILED:' {LOG} | head -5")
    out("== first error context ==\n" + o[-4500:])
    out("[done] rocjpeg-08 BUILD_FAILED")
    raise SystemExit
hb("rocDecode install")
rc, o = run(f"cmake --install {BLD} > {LOG}.inst 2>&1; echo INST_RC=$?; tail -3 {LOG}.inst; echo ---; find {PFX} -name '*.so*' | head; ls {PFX}/include/rocdecode 2>/dev/null | head -6; du -sh {PFX}")
out(o)
rc, o = run("ls /opt/rocm/lib/ | grep -iE 'rocjpeg|rocdecode' || echo STOCK_STILL_CLEAN")
out("stock check: " + o)
out("[done] rocjpeg-08-rocdecode-build")
