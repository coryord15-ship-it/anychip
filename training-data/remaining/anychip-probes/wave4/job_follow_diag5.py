import subprocess, threading, time, os
_stop=False
def hb():
    t0=time.time()
    while not _stop:
        time.sleep(20); print(f"[hb {int(time.time()-t0)}s]", flush=True)
threading.Thread(target=hb, daemon=True).start()
BIN=os.path.expanduser('~/wave4-llama/build/bin')
pr=subprocess.run([BIN+'/llama-cli','--help'],capture_output=True,text=True,timeout=60)
for line in (pr.stdout+pr.stderr).splitlines():
    if 'budget' in line.lower() or 'reasoning' in line.lower():
        print('HELP:', line.strip()[:220], flush=True)
MODEL='/mnt/nvme-stage/models/llm/meta-models/Muse-Glimmer-1.5-30B-GGUF/Particle-Muse-Glimmer-1.5-30B-Q3_K_M.gguf'
ENV=dict(os.environ, ROCR_VISIBLE_DEVICES='0')
prompt=("The river flows quietly through the valley. "*20)+"The special passcode for the archive is ZEPHYR-4815. "+("The train arrives after sunrise. "*20)+"\n\nQuestion: What is the special passcode for the archive? Answer with the code only.\nAnswer:"
variants=[
 ['--reasoning','off','-st','--simple-io','--chat-template-kwargs','{"enable_thinking":false}'],
 ['--reasoning-budget','0','-st','--simple-io'],
]
for extra in variants:
    cmd=[BIN+'/llama-cli','-m',MODEL,'-p',prompt,'-n','64','-c','2048','-ngl','99','-fa','1','--temp','0','--seed','42','--no-display-prompt']+extra
    try:
        pr=subprocess.run(cmd,capture_output=True,text=True,timeout=600,env=ENV)
        print(f"=== extra={extra} rc={pr.returncode} stdout_len={len(pr.stdout)}", flush=True)
        print("STDOUT_TAIL:", repr(pr.stdout[-900:]), flush=True)
    except Exception as e:
        print("ERR", extra, e, flush=True)
print("DIAG5 DONE", flush=True)
_stop=True
