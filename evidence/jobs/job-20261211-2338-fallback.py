import subprocess, os, time, re, statistics, base64, json

def sh(cmd, timeout=600, env=None):
    e = dict(os.environ); e["PATH"] = "/opt/rocm/bin:" + e.get("PATH", "")
    if env: e.update(env)
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, env=e)
        return r.returncode, (r.stdout or "") + (r.stderr or "")
    except subprocess.TimeoutExpired:
        return -99, "TIMEOUT"

print("FALLBACK START (rerun: unload Q-tip, restore at end)", flush=True)
FB_NEW = "Ly8gZmFsbGJhY2sgcHJvYmVyOiBoaXBibGFzIChyb2NCTEFTIHBhdGgpIEZQMTYgR0VNTSBOTiwgdGltZWQgcGVyIHNoYXBlLgojaW5jbHVkZSA8aGlwL2hpcF9ydW50aW1lLmg+CiNpbmNsdWRlIDxoaXBibGFzL2hpcGJsYXMuaD4KI2luY2x1ZGUgPGhpcC9oaXBfZnAxNi5oPgojaW5jbHVkZSA8Y3N0ZGlvPgojaW5jbHVkZSA8Y3N0ZGxpYj4KaW50IG1haW4oaW50IGFyZ2MsIGNoYXIqKiBhcmd2KXsKICAgIGlmIChhcmdjIDwgNCl7IHByaW50ZigidXNhZ2U6IE0gTiBLXG4iKTsgcmV0dXJuIDI7IH0KICAgIGludCBNID0gYXRvaShhcmd2WzFdKSwgTiA9IGF0b2koYXJndlsyXSksIEsgPSBhdG9pKGFyZ3ZbM10pOwogICAgaGlwU2V0RGV2aWNlKDApOwogICAgX19oYWxmICpkQSwgKmRCOyBmbG9hdCAqZEM7CiAgICBoaXBNYWxsb2MoJmRBLCAoc2l6ZV90KU0gKiBLICogMik7IGhpcE1hbGxvYygmZEIsIChzaXplX3QpSyAqIE4gKiAyKTsgaGlwTWFsbG9jKCZkQywgKHNpemVfdClNICogTiAqIDQpOwogICAgaGlwYmxhc0hhbmRsZV90IGg7IGhpcGJsYXNDcmVhdGUoJmgpOwogICAgZmxvYXQgYWxwaGEgPSAxLjBmLCBiZXRhID0gMC4wZjsKICAgIC8vIGhpcGJsYXMgaXMgY29sLW1ham9yOiBjb21wdXRlIENeVCAoTiB4IE0pID0gQl5UIChOIHggSykgKiBBXlQgKEsgeCBNKSB3aXRoIHJvdy1tYWpvciBpbnB1dHMKICAgIGF1dG8gZ2VtbSA9IFsmXSgpeyByZXR1cm4gaGlwYmxhc0dlbW1FeChoLCBISVBCTEFTX09QX04sIEhJUEJMQVNfT1BfTiwgTiwgTSwgSywgJmFscGhhLAogICAgICAgIGRCLCBISVBfUl8xNkYsIE4sIGRBLCBISVBfUl8xNkYsIEssICZiZXRhLCBkQywgSElQX1JfMzJGLCBOLAogICAgICAgIEhJUEJMQVNfQ09NUFVURV8zMkYsIEhJUEJMQVNfR0VNTV9ERUZBVUxUKTsgfTsKICAgIGlmIChnZW1tKCkgIT0gSElQQkxBU19TVEFUVVNfU1VDQ0VTUyl7IHByaW50ZigiSElQQkxBU19GQUlMXG4iKTsgcmV0dXJuIDE7IH0KICAgIGhpcERldmljZVN5bmNocm9uaXplKCk7CiAgICBoaXBFdmVudF90IGUwLCBlMTsgaGlwRXZlbnRDcmVhdGUoJmUwKTsgaGlwRXZlbnRDcmVhdGUoJmUxKTsKICAgIGhpcEV2ZW50UmVjb3JkKGUwKTsKICAgIGludCByZXBzID0gMjA7CiAgICBmb3IgKGludCBpID0gMDsgaSA8IHJlcHM7IGkrKykgZ2VtbSgpOwogICAgaGlwRXZlbnRSZWNvcmQoZTEpOyBoaXBEZXZpY2VTeW5jaHJvbml6ZSgpOwogICAgZmxvYXQgZWwgPSAwOyBoaXBFdmVudEVsYXBzZWRUaW1lKCZlbCwgZTAsIGUxKTsKICAgIGRvdWJsZSB0ZiA9IDIuMCAqIE0gKiBOICogSyAvIChlbCAvIHJlcHMgLyAxMDAwLjApIC8gMWUxMjsKICAgIHByaW50ZigiSElQQkxBUyAlZHglZHglZCB0Zj0lLjJmXG4iLCBNLCBOLCBLLCB0Zik7CiAgICByZXR1cm4gMDsKfQo="
for pat in ["llama-server", "ggml-rpc-server", "llama-bench", "llama-cli", "proof1201"]:
    sh(f"pkill -f '[{pat[0]}]{pat[1:]}'")
time.sleep(3)
D = "/home/user/fallback"; os.makedirs(D, exist_ok=True)
with open(os.path.join(D, "fallback_hipblas.cpp"), "wb") as f: f.write(base64.b64decode('Ly8gZmFsbGJhY2sgcHJvYmVyOiBoaXBibGFzIChyb2NCTEFTIHBhdGgpIEZQMTYgR0VNTSBOTiwgdGltZWQgcGVyIHNoYXBlLgojaW5jbHVkZSA8aGlwL2hpcF9ydW50aW1lLmg+CiNpbmNsdWRlIDxoaXBibGFzL2hpcGJsYXMuaD4KI2luY2x1ZGUgPGhpcC9oaXBfZnAxNi5oPgojaW5jbHVkZSA8Y3N0ZGlvPgojaW5jbHVkZSA8Y3N0ZGxpYj4KaW50IG1haW4oaW50IGFyZ2MsIGNoYXIqKiBhcmd2KXsKICAgIGlmIChhcmdjIDwgNCl7IHByaW50ZigidXNhZ2U6IE0gTiBLXG4iKTsgcmV0dXJuIDI7IH0KICAgIGludCBNID0gYXRvaShhcmd2WzFdKSwgTiA9IGF0b2koYXJndlsyXSksIEsgPSBhdG9pKGFyZ3ZbM10pOwogICAgaGlwU2V0RGV2aWNlKDApOwogICAgX19oYWxmICpkQSwgKmRCOyBmbG9hdCAqZEM7CiAgICBoaXBNYWxsb2MoJmRBLCAoc2l6ZV90KU0gKiBLICogMik7IGhpcE1hbGxvYygmZEIsIChzaXplX3QpSyAqIE4gKiAyKTsgaGlwTWFsbG9jKCZkQywgKHNpemVfdClNICogTiAqIDQpOwogICAgaGlwYmxhc0hhbmRsZV90IGg7IGhpcGJsYXNDcmVhdGUoJmgpOwogICAgZmxvYXQgYWxwaGEgPSAxLjBmLCBiZXRhID0gMC4wZjsKICAgIC8vIGhpcGJsYXMgaXMgY29sLW1ham9yOiBjb21wdXRlIENeVCAoTiB4IE0pID0gQl5UIChOIHggSykgKiBBXlQgKEsgeCBNKSB3aXRoIHJvdy1tYWpvciBpbnB1dHMKICAgIGF1dG8gZ2VtbSA9IFsmXSgpeyByZXR1cm4gaGlwYmxhc0dlbW1FeChoLCBISVBCTEFTX09QX04sIEhJUEJMQVNfT1BfTiwgTiwgTSwgSywgJmFscGhhLAogICAgICAgIGRCLCBISVBfUl8xNkYsIE4sIGRBLCBISVBfUl8xNkYsIEssICZiZXRhLCBkQywgSElQX1JfMzJGLCBOLAogICAgICAgIEhJUEJMQVNfQ09NUFVURV8zMkYsIEhJUEJMQVNfR0VNTV9ERUZBVUxUKTsgfTsKICAgIGlmIChnZW1tKCkgIT0gSElQQkxBU19TVEFUVVNfU1VDQ0VTUyl7IHByaW50ZigiSElQQkxBU19GQUlMXG4iKTsgcmV0dXJuIDE7IH0KICAgIGhpcERldmljZVN5bmNocm9uaXplKCk7CiAgICBoaXBFdmVudF90IGUwLCBlMTsgaGlwRXZlbnRDcmVhdGUoJmUwKTsgaGlwRXZlbnRDcmVhdGUoJmUxKTsKICAgIGhpcEV2ZW50UmVjb3JkKGUwKTsKICAgIGludCByZXBzID0gMjA7CiAgICBmb3IgKGludCBpID0gMDsgaSA8IHJlcHM7IGkrKykgZ2VtbSgpOwogICAgaGlwRXZlbnRSZWNvcmQoZTEpOyBoaXBEZXZpY2VTeW5jaHJvbml6ZSgpOwogICAgZmxvYXQgZWwgPSAwOyBoaXBFdmVudEVsYXBzZWRUaW1lKCZlbCwgZTAsIGUxKTsKICAgIGRvdWJsZSB0ZiA9IDIuMCAqIE0gKiBOICogSyAvIChlbCAvIHJlcHMgLyAxMDAwLjApIC8gMWUxMjsKICAgIHByaW50ZigiSElQQkxBUyAlZHglZHglZCB0Zj0lLjJmXG4iLCBNLCBOLCBLLCB0Zik7CiAgICByZXR1cm4gMDsKfQo='))
rc, out = sh(f"cd {D} && ROCM_PATH=/opt/rocm-7.2.4 /opt/rocm-7.2.4/bin/hipcc -O2 -o fallback_hipblas fallback_hipblas.cpp -I/opt/rocm-7.2.4/include -L/opt/rocm-7.2.4/lib -lhipblas -lamdhip64 2>&1 | grep -E 'error' | head; echo BUILD_DONE")
print(out[-300:], flush=True)
TOOL = "/home/user/joe-link/gap-probe/proof1201"; SIDE = "/home/user/hipblaslt-override/library"
def lt(m, n, k, override):
    env = dict(os.environ)
    if override: env["HIPBLASLT_TENSILE_LIBPATH"] = SIDE
    else: env.pop("HIPBLASLT_TENSILE_LIBPATH", None)
    xs = []
    for _ in range(3):
        try:
            p = subprocess.run([TOOL, str(m), str(n), str(k)], capture_output=True, text=True, env=env, timeout=300)
            mtf = re.search(r"defaultTF=([0-9.]+)", p.stdout + p.stderr)
            if mtf: xs.append(float(mtf.group(1)))
        except subprocess.TimeoutExpired: pass
    return round(statistics.median(xs), 2) if xs else None
def hb(m, n, k):
    rc, out = sh(f"HIP_VISIBLE_DEVICES=0 {D}/fallback_hipblas {m} {n} {k}", timeout=300)
    mtf = re.search(r"tf=([0-9.]+)", out)
    return float(mtf.group(1)) if mtf else None
SHAPES = [(128, 2048, 2048), (128, 4096, 4096), (256, 2048, 2048), (256, 4096, 4096), (512, 2048, 2048), (640, 2048, 2048), (640, 4096, 4096), (768, 2048, 2048), (768, 4096, 4096), (896, 2048, 2048), (896, 4096, 4096), (1024, 2048, 2048), (1024, 4096, 4096), (3712, 2048, 2048), (2048, 4096, 4096)]
results = {}
for (m, n, k) in SHAPES:
    stf, otf, htf = lt(m, n, k, False), lt(m, n, k, True), hb(m, n, k)
    if htf and otf:
        verdict = "COVERS (>=90% of override)" if htf >= 0.9 * otf else ("BEATS STOCK" if htf > (stf or 0) else "GAP REMAINS")
    else:
        verdict = "INCOMPLETE"
    results[f"{m}x{n}x{k}"] = {"lt_stock": stf, "lt_override": otf, "hipblas_fallback": htf, "verdict": verdict}
    print(f"FALLBACK {m}x{n}x{k} stock={stf} override={otf} hipblas={htf} -> {verdict}", flush=True)
with open(os.path.join(D, "fallback-results.json"), "w") as f: json.dump(results, f, indent=1)
cov = sum(1 for v in results.values() if v["verdict"].startswith("COVERS"))
print(f"FALLBACK DONE: {len(results)} shapes, covers={cov}", flush=True)
# session end: restore Q-tip (champion config)
LLAMA = "/home/user/src/llama.cpp"
MODEL = "/mnt/win-c/Users/coryo/.lmstudio/models/unsloth/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"
SRV = f"{LLAMA}/build-hip-rpc-dual/bin/llama-server"
cmd = (f"cd {LLAMA} && HIP_VISIBLE_DEVICES=0 setsid nohup {SRV} -m '{MODEL}' "
       f"-ngl 99 --n-cpu-moe 20 -c 131072 --cache-type-k q8_0 --cache-type-v q8_0 --flash-attn on "
       f"--host 0.0.0.0 --port 8080 > /home/user/fallback/qtip-restore.log 2>&1 < /dev/null & echo started")
sh(cmd, timeout=60)
healthy = False
for i in range(24):
    time.sleep(5)
    rc, out = sh("curl -s --max-time 5 http://127.0.0.1:8080/health", timeout=30)
    if "ok" in out.lower(): healthy = True; break
print("QTIP_HEALTHY" if healthy else "QTIP_NOT_HEALTHY_YET", flush=True)
print("FALLBACK END - SESSION COMPLETE", flush=True)
