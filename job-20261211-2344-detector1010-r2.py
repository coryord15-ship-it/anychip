import subprocess, base64, os, json
def run_probe(m, n, k, env):
    r = subprocess.run([os.path.expanduser("~/detector-1010/probe2"), str(m), str(n), str(k)],
                       capture_output=True, text=True, timeout=300, env=env)
    line = (r.stdout or "").strip()
    if line.startswith("TF "):
        p = line.split(); return float(p[2]), ""
    return None, (line + " " + (r.stderr or "")[-200:]).strip()
D = os.path.expanduser("~/detector-1010"); os.makedirs(D, exist_ok=True)
print("DETECTOR-1010 ROUND 2 START (rocBLAS path; Q-tip untouched - device 1 only)", flush=True)
with open(os.path.join(D, "probe2.cpp"), "wb") as f: f.write(base64.b64decode("Ly8gZGV0ZWN0b3Igcm91bmQtMiBwcm9iZXI6IGhpcEJMQVMgKHJvY0JMQVMgcGF0aCkgRlAxNiBHRU1NIE5OLCB0aW1lZC4KLy8gU2FtZSBjb2wtbWFqb3IgdHJpY2sgYXMgZmFsbGJhY2tfaGlwYmxhcy5jcHA7IGFkYXB0aXZlIHJlcHMuCi8vIFByaW50cyAiVEYgTXhOeEsgPHRmPiIgb3IgIkZBSUwgTXhOeEsgPHN0YWdlPiIuCiNpbmNsdWRlIDxoaXAvaGlwX3J1bnRpbWUuaD4KI2luY2x1ZGUgPGhpcGJsYXMvaGlwYmxhcy5oPgojaW5jbHVkZSA8aGlwL2hpcF9mcDE2Lmg+CiNpbmNsdWRlIDxjc3RkaW8+CiNpbmNsdWRlIDxjc3RkbGliPgojaW5jbHVkZSA8Y21hdGg+CmludCBtYWluKGludCBhcmdjLCBjaGFyKiogYXJndil7CiAgICBpZiAoYXJnYyA8IDQpeyBwcmludGYoInVzYWdlOiBNIE4gS1xuIik7IHJldHVybiAyOyB9CiAgICBpbnQgTSA9IGF0b2koYXJndlsxXSksIE4gPSBhdG9pKGFyZ3ZbMl0pLCBLID0gYXRvaShhcmd2WzNdKTsKICAgIGhpcFNldERldmljZSgwKTsKICAgIF9faGFsZiAqZEEsICpkQjsgZmxvYXQgKmRDOwogICAgaWYgKGhpcE1hbGxvYygmZEEsIChzaXplX3QpTSpLKjIpIHx8IGhpcE1hbGxvYygmZEIsIChzaXplX3QpSypOKjIpIHx8IGhpcE1hbGxvYygmZEMsIChzaXplX3QpTSpOKjQpKXsKICAgICAgICBwcmludGYoIkZBSUwgJWR4JWR4JWQgYWxsb2NcbiIsIE0sIE4sIEspOyByZXR1cm4gMTsgfQogICAgaGlwYmxhc0hhbmRsZV90IGg7CiAgICBpZiAoaGlwYmxhc0NyZWF0ZSgmaCkgIT0gSElQQkxBU19TVEFUVVNfU1VDQ0VTUyl7IHByaW50ZigiRkFJTCAlZHglZHglZCBjcmVhdGVcbiIsIE0sIE4sIEspOyByZXR1cm4gMTsgfQogICAgZmxvYXQgYWxwaGEgPSAxLjBmLCBiZXRhID0gMC4wZjsKICAgIGF1dG8gZ2VtbSA9IFsmXSgpeyByZXR1cm4gaGlwYmxhc0dlbW1FeChoLCBISVBCTEFTX09QX04sIEhJUEJMQVNfT1BfTiwgTiwgTSwgSywgJmFscGhhLAogICAgICAgIGRCLCBISVBfUl8xNkYsIE4sIGRBLCBISVBfUl8xNkYsIEssICZiZXRhLCBkQywgSElQX1JfMzJGLCBOLAogICAgICAgIEhJUEJMQVNfQ09NUFVURV8zMkYsIEhJUEJMQVNfR0VNTV9ERUZBVUxUKTsgfTsKICAgIGlmIChnZW1tKCkgIT0gSElQQkxBU19TVEFUVVNfU1VDQ0VTUyl7IHByaW50ZigiRkFJTCAlZHglZHglZCBnZW1tXG4iLCBNLCBOLCBLKTsgcmV0dXJuIDE7IH0KICAgIGhpcERldmljZVN5bmNocm9uaXplKCk7CiAgICBkb3VibGUgZmxvcHMgPSAyLjAqTSpOKks7CiAgICBpbnQgcmVwcyA9IChpbnQpZm1heCgzLjAsIGZtaW4oMjAuMCwgMmUxMSAvIGZsb3BzKSk7CiAgICBoaXBFdmVudF90IGUwLCBlMTsgaGlwRXZlbnRDcmVhdGUoJmUwKTsgaGlwRXZlbnRDcmVhdGUoJmUxKTsKICAgIGhpcEV2ZW50UmVjb3JkKGUwKTsKICAgIGZvciAoaW50IGkgPSAwOyBpIDwgcmVwczsgaSsrKSBnZW1tKCk7CiAgICBoaXBFdmVudFJlY29yZChlMSk7IGhpcERldmljZVN5bmNocm9uaXplKCk7CiAgICBmbG9hdCBlbCA9IDA7IGhpcEV2ZW50RWxhcHNlZFRpbWUoJmVsLCBlMCwgZTEpOwogICAgZG91YmxlIHRmID0gZmxvcHMgLyAoZWwgLyByZXBzIC8gMTAwMC4wKSAvIDFlMTI7CiAgICBwcmludGYoIlRGICVkeCVkeCVkICUuMmZcbiIsIE0sIE4sIEssIHRmKTsKICAgIHJldHVybiAwOwp9Cg=="))
r = subprocess.run(f"hipcc --offload-arch=gfx1010 -O3 -o {D}/probe2 {D}/probe2.cpp -lhipblas 2>&1 | tail -2", shell=True, capture_output=True, text=True, timeout=600)
print("BUILD:", r.stdout.strip()[-200:], flush=True)
base_env = dict(os.environ, HIP_VISIBLE_DEVICES="1")
fixed_env = dict(base_env, LD_LIBRARY_PATH=os.path.expanduser("~/rocblas-gfx1010-install/lib") + ":" + os.environ.get("LD_LIBRARY_PATH", ""))
results = {}
shapes = [(128, 128, 128), (128, 2048, 2048), (128, 2048, 4096), (128, 4096, 2048), (128, 4096, 4096), (192, 192, 192), (192, 2048, 2048), (192, 2048, 4096), (192, 4096, 2048), (192, 4096, 4096), (256, 256, 256), (256, 2048, 2048), (256, 2048, 4096), (256, 4096, 2048), (256, 4096, 4096), (384, 384, 384), (384, 2048, 2048), (384, 2048, 4096), (384, 4096, 2048), (384, 4096, 4096), (512, 128, 2048), (512, 192, 2048), (512, 256, 2048), (512, 384, 2048), (512, 512, 512), (512, 512, 2048), (512, 704, 2048), (512, 1024, 2048), (512, 1472, 2048), (512, 2048, 128), (512, 2048, 192), (512, 2048, 256), (512, 2048, 384), (512, 2048, 512), (512, 2048, 704), (512, 2048, 1024), (512, 2048, 1472), (512, 2048, 2048), (512, 2048, 2880), (512, 2048, 4096), (512, 2048, 5824), (512, 2048, 8192), (512, 2880, 2048), (512, 4096, 2048), (512, 4096, 4096), (512, 5824, 2048), (512, 8192, 2048), (704, 704, 704), (704, 2048, 2048), (704, 2048, 4096), (704, 4096, 2048), (704, 4096, 4096), (1024, 1024, 1024), (1024, 2048, 2048), (1024, 2048, 4096), (1024, 4096, 2048), (1024, 4096, 4096), (1472, 1472, 1472), (1472, 2048, 2048), (1472, 2048, 4096), (1472, 4096, 2048), (1472, 4096, 4096), (2048, 128, 2048), (2048, 192, 2048), (2048, 256, 2048), (2048, 384, 2048), (2048, 512, 2048), (2048, 704, 2048), (2048, 1024, 2048), (2048, 1472, 2048), (2048, 2048, 128), (2048, 2048, 192), (2048, 2048, 256), (2048, 2048, 384), (2048, 2048, 512), (2048, 2048, 704), (2048, 2048, 1024), (2048, 2048, 1472), (2048, 2048, 2048), (2048, 2048, 2880), (2048, 2048, 4096), (2048, 2048, 5824), (2048, 2048, 8192), (2048, 2880, 2048), (2048, 4096, 2048), (2048, 4096, 4096), (2048, 5824, 2048), (2048, 8192, 2048), (2880, 2048, 2048), (2880, 2048, 4096), (2880, 2880, 2880), (2880, 4096, 2048), (2880, 4096, 4096), (4096, 2048, 2048), (4096, 2048, 4096), (4096, 4096, 2048), (4096, 4096, 4096), (5824, 2048, 2048), (5824, 2048, 4096), (5824, 4096, 2048), (5824, 4096, 4096), (5824, 5824, 5824), (8192, 2048, 2048), (8192, 2048, 4096), (8192, 4096, 2048), (8192, 4096, 4096), (8192, 8192, 8192)]
for i, (m, n, k) in enumerate(shapes):
    tf, err = run_probe(m, n, k, base_env)
    tag = "stock"
    if tf is None:
        tf2, err2 = run_probe(m, n, k, fixed_env)
        if tf2 is not None: tf, tag = tf2, "from-source"
        else: err = err or err2
    results[f"{m}x{n}x{k}"] = {"tf": tf, "via": tag if tf is not None else None, "err": err if tf is None else ""}
    if i % 25 == 0: print(f"progress {i}/{len(shapes)}", flush=True)
json.dump(results, open(os.path.join(D, "round2-results.json"), "w"), indent=1)
ok = sum(1 for v in results.values() if v["tf"] is not None)
fixed = sum(1 for v in results.values() if v.get("via") == "from-source")
print(f"MEASURED {ok}/{len(shapes)} (via from-source retry: {fixed})", flush=True)
for key in sorted(results, key=lambda s: (results[s]["tf"] is None, results[s]["tf"] or 0)):
    v = results[key]
    print("RES", key, v["tf"], v["via"] or "", ("ERR " + v["err"][:120]) if v["tf"] is None else "", flush=True)
print("DETECTOR-1010 ROUND 2 END (Q-tip was never unloaded)", flush=True)
