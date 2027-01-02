import subprocess, threading, time, os
_stop=False
def hb():
    t0=time.time()
    while not _stop:
        time.sleep(20); print(f"[hb {int(time.time()-t0)}s]", flush=True)
threading.Thread(target=hb, daemon=True).start()
BIN=os.path.expanduser('~/wave4-llama/build/bin')
MODEL='/mnt/nvme-stage/models/llm/meta-models/Muse-Glimmer-1.5-30B-GGUF/Particle-Muse-Glimmer-1.5-30B-Q3_K_M.gguf'
ENV=dict(os.environ, ROCR_VISIBLE_DEVICES='0')
prompt=("The river flows quietly through the valley. "*20)+"The special passcode for the archive is ZEPHYR-4815. "+("The train arrives after sunrise. "*20)+"\n\nQuestion: What is the special passcode for the archive? Answer with the code only.\nAnswer:"
variants=[
 ['--no-jinja','--reasoning','off','-st','--simple-io'],
 ['--no-jinja','--reasoning','off','-st','--simple-io','-v'],
]
for extra in variants:
    cmd=[BIN+'/llama-cli','-m',MODEL,'-p',prompt,'-n','32','-c','2048','-ngl','99','-fa','1','--temp','0','--seed','42','--no-display-prompt']+extra
    pr=subprocess.run(cmd,capture_output=True,text=True,timeout=600,env=ENV)
    print(f"=== extra={extra} rc={pr.returncode} stdout_len={len(pr.stdout)} stderr_len={len(pr.stderr)}", flush=True)
    print("STDOUT_TAIL:", repr(pr.stdout[-1500:]), flush=True)
    print("STDERR_TAIL:", repr(pr.stderr[-800:]), flush=True)
print("DIAG3 DONE", flush=True)
_stop=True
