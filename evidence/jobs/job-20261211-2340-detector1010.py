import subprocess, base64, os, time, json
def sh(c, t=1800):
    return subprocess.run(c, shell=True, capture_output=True, text=True, timeout=t).stdout
D = os.path.expanduser("~/detector-1010"); os.makedirs(D, exist_ok=True)
print("DETECTOR-1010 START (unload Q-tip, restore at end)", flush=True)
for pat in ["llama-server", "ggml-rpc-server", "llama-bench", "llama-cli", "proof1201"]:
    sh(f"pkill -f '[{pat[0]}]{pat[1:]}'")
time.sleep(3)
with open(os.path.join(D, "probe.cpp"), "wb") as f: f.write(base64.b64decode("Ly8gZGV0ZWN0b3IgcHJvYmVyOiBoaXBCTEFTTHQgaGV1cmlzdGljLXBpY2sgRlAxNiBOTiBHRU1NLCB0aW1lZCBwZXIgc2hhcGUuCi8vIEFkYXB0aXZlIHJlcHMga2VlcCBodWdlIHNoYXBlcyBhZmZvcmRhYmxlLiBQcmludHMgIlRGIE14TnhLIDx0Zj4iIG9yIEZBSUwuCiNpbmNsdWRlIDxoaXAvaGlwX3J1bnRpbWUuaD4KI2luY2x1ZGUgPGhpcGJsYXNsdC9oaXBibGFzbHQuaD4KI2luY2x1ZGUgPGhpcC9oaXBfZnAxNi5oPgojaW5jbHVkZSA8Y3N0ZGlvPgojaW5jbHVkZSA8Y3N0ZGxpYj4KI2luY2x1ZGUgPGNtYXRoPgppbnQgbWFpbihpbnQgYXJnYywgY2hhcioqIGFyZ3YpewogICAgaWYgKGFyZ2MgPCA0KXsgcHJpbnRmKCJ1c2FnZTogTSBOIEtcbiIpOyByZXR1cm4gMjsgfQogICAgaW50IE0gPSBhdG9pKGFyZ3ZbMV0pLCBOID0gYXRvaShhcmd2WzJdKSwgSyA9IGF0b2koYXJndlszXSk7CiAgICBoaXBTZXREZXZpY2UoMCk7CiAgICBfX2hhbGYgKmRBLCAqZEI7IGZsb2F0ICpkQzsKICAgIGlmIChoaXBNYWxsb2MoJmRBLCAoc2l6ZV90KU0qSyoyKSB8fCBoaXBNYWxsb2MoJmRCLCAoc2l6ZV90KUsqTioyKSB8fCBoaXBNYWxsb2MoJmRDLCAoc2l6ZV90KU0qTio0KSl7CiAgICAgICAgcHJpbnRmKCJGQUlMICVkeCVkeCVkIGFsbG9jXG4iLCBNLCBOLCBLKTsgcmV0dXJuIDE7IH0KICAgIGhpcGJsYXNMdEhhbmRsZV90IGg7IGhpcGJsYXNMdENyZWF0ZSgmaCk7CiAgICBoaXBibGFzTHRNYXRyaXhMYXlvdXRfdCBhRCwgYkQsIGNEOwogICAgaGlwYmxhc0x0TWF0cml4TGF5b3V0Q3JlYXRlKCZhRCwgSElQX1JfMTZGLCBNLCBLLCBNKTsKICAgIGhpcGJsYXNMdE1hdHJpeExheW91dENyZWF0ZSgmYkQsIEhJUF9SXzE2RiwgSywgTiwgSyk7CiAgICBoaXBibGFzTHRNYXRyaXhMYXlvdXRDcmVhdGUoJmNELCBISVBfUl8zMkYsIE0sIE4sIE0pOwogICAgaGlwYmxhc0x0TWF0bXVsRGVzY190IGRlc2M7IGhpcGJsYXNMdE1hdG11bERlc2NDcmVhdGUoJmRlc2MsIEhJUEJMQVNfQ09NUFVURV8zMkYsIEhJUF9SXzMyRik7CiAgICBoaXBibGFzTHRNYXRtdWxQcmVmZXJlbmNlX3QgcHJlZjsgaGlwYmxhc0x0TWF0bXVsUHJlZmVyZW5jZUNyZWF0ZSgmcHJlZik7CiAgICBzaXplX3Qgd3MgPSAzMnU8PDIwOyBoaXBibGFzTHRNYXRtdWxQcmVmZXJlbmNlU2V0QXR0cmlidXRlKHByZWYsIEhJUEJMQVNMVF9NQVRNVUxfUFJFRl9NQVhfV09SS1NQQUNFX0JZVEVTLCAmd3MsIHNpemVvZih3cykpOwogICAgaGlwYmxhc0x0TWF0bXVsSGV1cmlzdGljUmVzdWx0X3QgcmVzWzhdOyBpbnQgY250ID0gMDsKICAgIGlmIChoaXBibGFzTHRNYXRtdWxBbGdvR2V0SGV1cmlzdGljKGgsIGRlc2MsIGFELCBiRCwgY0QsIGNELCBwcmVmLCA4LCByZXMsICZjbnQpICE9IEhJUEJMQVNfU1RBVFVTX1NVQ0NFU1MgfHwgY250ID09IDApewogICAgICAgIHByaW50ZigiRkFJTCAlZHglZHglZCBoZXVyaXN0aWNcbiIsIE0sIE4sIEspOyByZXR1cm4gMTsgfQogICAgZmxvYXQgYWxwaGEgPSAxLjBmLCBiZXRhID0gMC4wZjsgaGlwU3RyZWFtX3Qgc3RyZWFtID0gMDsKICAgIGF1dG8gcnVuID0gWyZdKCl7IHJldHVybiBoaXBibGFzTHRNYXRtdWwoaCwgZGVzYywgJmFscGhhLCBkQSwgYUQsIGRCLCBiRCwgJmJldGEsIGRDLCBjRCwgZEMsIGNELCAmcmVzWzBdLmFsZ28sIG51bGxwdHIsIDAsIHN0cmVhbSk7IH07CiAgICBpZiAocnVuKCkgIT0gSElQQkxBU19TVEFUVVNfU1VDQ0VTUyl7IHByaW50ZigiRkFJTCAlZHglZHglZCBnZW1tXG4iLCBNLCBOLCBLKTsgcmV0dXJuIDE7IH0KICAgIGhpcERldmljZVN5bmNocm9uaXplKCk7CiAgICBkb3VibGUgZmxvcHMgPSAyLjAqTSpOKks7CiAgICBpbnQgcmVwcyA9IChpbnQpZm1heCgzLjAsIGZtaW4oMjAuMCwgMmUxMSAvIGZsb3BzKSk7CiAgICBoaXBFdmVudF90IGUwLCBlMTsgaGlwRXZlbnRDcmVhdGUoJmUwKTsgaGlwRXZlbnRDcmVhdGUoJmUxKTsKICAgIGhpcEV2ZW50UmVjb3JkKGUwKTsKICAgIGZvciAoaW50IGkgPSAwOyBpIDwgcmVwczsgaSsrKSBydW4oKTsKICAgIGhpcEV2ZW50UmVjb3JkKGUxKTsgaGlwRGV2aWNlU3luY2hyb25pemUoKTsKICAgIGZsb2F0IGVsID0gMDsgaGlwRXZlbnRFbGFwc2VkVGltZSgmZWwsIGUwLCBlMSk7CiAgICBkb3VibGUgdGYgPSBmbG9wcyAvIChlbCAvIHJlcHMgLyAxMDAwLjApIC8gMWUxMjsKICAgIHByaW50ZigiVEYgJWR4JWR4JWQgJS4yZlxuIiwgTSwgTiwgSywgdGYpOwogICAgcmV0dXJuIDA7Cn0K"))
r = subprocess.run(f"hipcc --offload-arch=gfx1010 -O3 -o {D}/probe {D}/probe.cpp -lhipblaslt 2>&1 | tail -3", shell=True, capture_output=True, text=True, timeout=600)
print("BUILD:", r.stdout.strip()[-300:], flush=True)
env = dict(os.environ, HIP_VISIBLE_DEVICES="1")
results = {}
shapes = [(128, 128, 128), (128, 2048, 2048), (128, 2048, 4096), (128, 4096, 2048), (128, 4096, 4096), (192, 192, 192), (192, 2048, 2048), (192, 2048, 4096), (192, 4096, 2048), (192, 4096, 4096), (256, 256, 256), (256, 2048, 2048), (256, 2048, 4096), (256, 4096, 2048), (256, 4096, 4096), (384, 384, 384), (384, 2048, 2048), (384, 2048, 4096), (384, 4096, 2048), (384, 4096, 4096), (512, 128, 2048), (512, 192, 2048), (512, 256, 2048), (512, 384, 2048), (512, 512, 512), (512, 512, 2048), (512, 704, 2048), (512, 1024, 2048), (512, 1472, 2048), (512, 2048, 128), (512, 2048, 192), (512, 2048, 256), (512, 2048, 384), (512, 2048, 512), (512, 2048, 704), (512, 2048, 1024), (512, 2048, 1472), (512, 2048, 2048), (512, 2048, 2880), (512, 2048, 4096), (512, 2048, 5824), (512, 2048, 8192), (512, 2880, 2048), (512, 4096, 2048), (512, 4096, 4096), (512, 5824, 2048), (512, 8192, 2048), (704, 704, 704), (704, 2048, 2048), (704, 2048, 4096), (704, 4096, 2048), (704, 4096, 4096), (1024, 1024, 1024), (1024, 2048, 2048), (1024, 2048, 4096), (1024, 4096, 2048), (1024, 4096, 4096), (1472, 1472, 1472), (1472, 2048, 2048), (1472, 2048, 4096), (1472, 4096, 2048), (1472, 4096, 4096), (2048, 128, 2048), (2048, 192, 2048), (2048, 256, 2048), (2048, 384, 2048), (2048, 512, 2048), (2048, 704, 2048), (2048, 1024, 2048), (2048, 1472, 2048), (2048, 2048, 128), (2048, 2048, 192), (2048, 2048, 256), (2048, 2048, 384), (2048, 2048, 512), (2048, 2048, 704), (2048, 2048, 1024), (2048, 2048, 1472), (2048, 2048, 2048), (2048, 2048, 2880), (2048, 2048, 4096), (2048, 2048, 5824), (2048, 2048, 8192), (2048, 2880, 2048), (2048, 4096, 2048), (2048, 4096, 4096), (2048, 5824, 2048), (2048, 8192, 2048), (2880, 2048, 2048), (2880, 2048, 4096), (2880, 2880, 2880), (2880, 4096, 2048), (2880, 4096, 4096), (4096, 2048, 2048), (4096, 2048, 4096), (4096, 4096, 2048), (4096, 4096, 4096), (5824, 2048, 2048), (5824, 2048, 4096), (5824, 4096, 2048), (5824, 4096, 4096), (5824, 5824, 5824), (8192, 2048, 2048), (8192, 2048, 4096), (8192, 4096, 2048), (8192, 4096, 4096), (8192, 8192, 8192)]
for i, (m, n, k) in enumerate(shapes):
    r = subprocess.run([f"{D}/probe", str(m), str(n), str(k)], capture_output=True, text=True, timeout=300, env=env)
    line = (r.stdout or "").strip()
    if line.startswith("TF "):
        parts = line.split(); results[parts[1]] = float(parts[2])
    else:
        results[f"{m}x{n}x{k}"] = None
    if i % 20 == 0: print(f"progress {i}/{len(shapes)}", flush=True)
json.dump(results, open(os.path.join(D, "coarse-results.json"), "w"), indent=1)
ok = sum(1 for v in results.values() if v is not None)
print(f"MEASURED {ok}/{len(shapes)} shapes", flush=True)
for key in sorted(results, key=lambda s: (results[s] is None, results[s] or 0)):
    print("RES", key, results[key], flush=True)
# restore Q-tip (champion config)
MODEL = "/mnt/win-c/Users/coryo/.lmstudio/models/unsloth/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"
BIN = "/home/user/src/llama.cpp/build-hip-rpc-dual/bin/llama-server"
sh("pkill -f '[p]robe'"); time.sleep(2)
subprocess.Popen(f"HIP_VISIBLE_DEVICES=0 nohup {BIN} -m {MODEL} -ngl 99 --n-cpu-moe 20 -c 131072 --cache-type-k q8_0 --cache-type-v q8_0 --flash-attn on --port 8080 > ~/qtip-restore.log 2>&1 &", shell=True)
healthy = False
for _ in range(40):
    time.sleep(5)
    if '"status":"ok"' in sh("curl -s http://127.0.0.1:8080/health"): healthy = True; break
print("QTIP_HEALTHY" if healthy else "QTIP_NOT_HEALTHY", flush=True)
print("DETECTOR-1010 END", flush=True)
