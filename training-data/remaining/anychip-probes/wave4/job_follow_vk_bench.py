import subprocess, threading, time, os, json, re
_stop=False
def hb():
    t0=time.time()
    while not _stop:
        time.sleep(30); print(f"[hb {int(time.time()-t0)}s]", flush=True)
threading.Thread(target=hb, daemon=True).start()
HOME=os.path.expanduser("~")
OUT=os.path.join(HOME,"wave4-results-follow-vk"); os.makedirs(OUT,exist_ok=True)
jf=open(OUT+'/results.jsonl','w')
def emit(row):
    jf.write(json.dumps(row)+'\n'); jf.flush()
    print('[%s] %s'%(time.strftime('%H:%M:%S'),str(row)[:900]),flush=True)
BIN=os.path.expanduser('~/wave4-llama-vk/build/bin')
MODEL='/mnt/nvme-stage/models/llm/meta-models/Muse-Glimmer-1.5-30B-GGUF/Particle-Muse-Glimmer-1.5-30B-Q3_K_M.gguf'
def run(cmd,t=1200,env=None):
    t0=time.time()
    try:
        pr=subprocess.run(cmd,shell=True,capture_output=True,text=True,timeout=t,env=env)
        return pr.returncode, pr.stdout+"\n"+pr.stderr, round(time.time()-t0,1)
    except subprocess.TimeoutExpired as e:
        return -99,'TIMEOUT',round(time.time()-t0,1)
def vram():
    rc,out,_=run("/opt/rocm/bin/rocm-smi --showmeminfo vram 2>/dev/null | grep -i 'GPU\\[0\\]'",60,env=dict(os.environ))
    return out.strip()[:250]
emit({'phase':'vram_baseline','vram':vram()})
rc,out,_=run(f"{BIN}/llama-bench --list-devices 2>&1",120,env=dict(os.environ))
emit({'phase':'list_devices','rc':rc,'out':out[:1500]})
# ggml_vulkan enumeration from a version call
rc2,out2,_=run(f"{BIN}/llama-bench --version 2>&1 | head -20",120,env=dict(os.environ))
emit({'phase':'vk_enum','out':out2[:1500]})
# find 9070 index in ggml_vulkan list: lines like "ggml_vulkan: N = AMD Radeon RX 9070 XT"
idx=None
for m in re.finditer(r'ggml_vulkan:\s*(\d+)\s*=\s*([^\n]*9070[^\n]*)', out2):
    idx=int(m.group(1)); name=m.group(2)
if idx is None:
    # fallback: parse --list-devices lines "VulkanN: AMD Radeon RX 9070 XT"
    for m in re.finditer(r'Vulkan(\d+)[^\n]*9070', out):
        idx=int(m.group(1)); name='via list-devices'
emit({'phase':'device_selected','index':idx,'name':name if idx is not None else None})
if idx is None:
    jf.close(); print('VK_BENCH DONE (no 9070 found)',flush=True); _stop=True; raise SystemExit
ENV=dict(os.environ, GGML_VULKAN_DEVICE=str(idx))
def bench(tag,args):
    rc,out,secs=run(f"{BIN}/llama-bench -m {MODEL} -ngl 99 {args}",1200,env=ENV)
    rows=[l for l in out.splitlines() if '|' in l and ('pp' in l or 'tg' in l)]
    devlines=[l for l in out.splitlines() if '9070' in l or 'Vulkan' in l][:4]
    emit({'phase':tag,'rc':rc,'secs':secs,'rows':rows,'dev_lines':devlines,'tail':out[-500:] if rc!=0 else ''})
bench('vk_fa1_p4096','-p 4096 -n 128 -fa 1 -ctk f16 -ctv f16')
bench('vk_fa0_p4096','-p 4096 -n 128 -fa 0 -ctk f16 -ctv f16')
bench('vk_fa1_p16384','-p 16384 -n 128 -fa 1 -ctk f16 -ctv f16')
bench('vk_fa0_p16384','-p 16384 -n 128 -fa 0 -ctk f16 -ctv f16')
emit({'phase':'vram_after','vram':vram()})
jf.close(); print('VK_BENCH DONE',flush=True); _stop=True
