import subprocess, threading, time, os
_stop=False
def hb():
    t0=time.time()
    while not _stop:
        time.sleep(20); print(f"[hb {int(time.time()-t0)}s]", flush=True)
threading.Thread(target=hb, daemon=True).start()
def run(cmd,t=120):
    try:
        pr=subprocess.run(cmd,shell=True,capture_output=True,text=True,timeout=t)
        return pr.returncode, pr.stdout+"\n"+pr.stderr
    except Exception as e: return -99,str(e)
rc,out=run("ps aux | grep -i -E 'llama|wave4' | grep -v grep")
print("PROCS:\n", out[:2000], flush=True)
rc,out=run("/opt/rocm/bin/rocm-smi --showmeminfo vram 2>/dev/null | grep -i used; /opt/rocm/bin/rocm-smi 2>/dev/null | head -30")
print("VRAM1:\n", out[:2000], flush=True)
rc,out=run("pkill -f llama-cli; pkill -f llama-server; pkill -f llama-bench; sleep 5; /opt/rocm/bin/rocm-smi --showmeminfo vram 2>/dev/null | grep -i used")
print("VRAM_AFTER_PKILL:\n", out[:1000], flush=True)
print("VRAMCHECK DONE", flush=True)
_stop=True
