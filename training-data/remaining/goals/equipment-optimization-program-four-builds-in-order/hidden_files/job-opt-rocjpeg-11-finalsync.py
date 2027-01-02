#!/usr/bin/env python3
# rocJPEG/rocDecode job 11 (final): push the completed phases to the box copy
# and run the closing verifications — stock /opt/rocm still clean, side
# prefixes present, served tab states.
import os, subprocess, base64, json
try: os.nice(10)
except Exception: pass
def out(s=""): print(s, flush=True)
def hb(s): print(f"[hb] {s}", flush=True)
def run(cmd, timeout=120):
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, executable="/bin/bash")
        return r.returncode, ((r.stdout or "") + (r.stderr or "")).strip()
    except Exception as ex:
        return -9, f"ERR {ex}"
data = base64.b64decode('TRAINING_PAYLOAD payloads/af62615549546ecc.b64.txt')
open("~/joe-link/opt-rocjpeg-phases.json", "wb").write(data)
back = json.loads(open("~/joe-link/opt-rocjpeg-phases.json", "rb").read().decode())
out("box phases states: " + ", ".join(f"{i+1}:{it['state']}" for i, it in enumerate(back["items"])))
hb("closing verifications")
rc, o = run("ls /opt/rocm/lib/ | grep -iE 'rocjpeg|rocdecode' || echo STOCK_CLEAN_NO_LIBS; ls /opt/rocm/include/ | grep -iE 'rocjpeg|rocdecode' || echo STOCK_CLEAN_NO_HEADERS; ls -la ~/rocjpeg-install/lib/librocjpeg.so.1.4.0 ~/rocdecode-install/lib/librocdecode.so.1.7.0; sha256sum ~/rocjpeg-install/lib/librocjpeg.so.1.4.0 ~/rocdecode-install/lib/librocdecode.so.1.7.0 | cut -c1-70")
out(o)
out("[done] rocjpeg-11-finalsync")
