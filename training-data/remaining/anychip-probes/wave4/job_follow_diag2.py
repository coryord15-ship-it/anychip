import subprocess, threading, time, os
_stop=False
def hb():
    t0=time.time()
    while not _stop:
        time.sleep(20); print(f"[hb {int(time.time()-t0)}s]", flush=True)
threading.Thread(target=hb, daemon=True).start()
BIN=os.path.expanduser('~/wave4-llama/build/bin')
pr=subprocess.run([BIN+'/llama-cli','--help'],capture_output=True,text=True,timeout=60)
help_txt=pr.stdout+pr.stderr
for kw in ('conversation','cnv','chat','simple','timing','verbose','log-'):
    for line in help_txt.splitlines():
        if kw in line.lower():
            print(kw.upper(), ':', line.strip()[:200], flush=True)
print("DIAG2 DONE", flush=True)
_stop=True
