import subprocess
def run(c,t=120):
    r=subprocess.run(c,shell=True,capture_output=True,text=True,timeout=t); return (r.stdout+r.stderr).strip()
print("=== cli.err tail ==="); print(run("tail -c 2500 ~/champion-profile/cli.err"))
print("=== cli.out tail ==="); print(run("tail -c 800 ~/champion-profile/cli.out"))
print("=== bench moe20 jsonl ==="); print(run("cat ~/champion-profile/bench-moe20.jsonl | head -c 1500"))
print("=== bench moe20 stderr head ==="); print(run("head -c 1200 ~/champion-profile/bench-moe20.stderr.txt"))
print("[done] diag")
import time; print("HOLD",flush=True); time.sleep(15)
