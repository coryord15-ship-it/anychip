# shared needle logic included via exec in part jobs
import subprocess, threading, time, os, json, re

_stop = False
def heartbeat():
    t0 = time.time()
    while not _stop:
        time.sleep(30); print(f"[hb {int(time.time()-t0)}s]", flush=True)
threading.Thread(target=heartbeat, daemon=True).start()

HOME = os.path.expanduser("~")
BIN = os.path.expanduser('~/wave4-llama/build/bin')
MODEL = '/mnt/nvme-stage/models/llm/meta-models/Muse-Glimmer-1.5-30B-GGUF/Particle-Muse-Glimmer-1.5-30B-Q3_K_M.gguf'
CODE = 'ZEPHYR-4815'
NEEDLE = f"The special passcode for the archive is {CODE}."
QUESTION = "\n\nQuestion: What is the special passcode for the archive? Answer with the code only.\nAnswer:"
SENTENCES = [
    "The river flows quietly through the valley in the early morning light.",
    "A small garden behind the library is tended by volunteers every spring.",
    "The train arrives at the station shortly after sunrise each weekday.",
    "She kept a notebook of recipes gathered from neighbours and friends.",
    "The old lighthouse has guided ships along this coast for a century.",
    "Farmers bring their produce to the market square on Saturday mornings.",
    "The workshop repairs bicycles, clocks, and other household machines.",
    "Children walk to school along the path beside the stone wall.",
]
ENV = dict(os.environ, ROCR_VISIBLE_DEVICES='0')

def run_cli(prompt, ctx, ctk, ctv, n=32, t=1200):
    cmd = [BIN + '/llama-cli', '-m', MODEL, '-p', prompt, '-n', str(n),
           '-c', str(ctx), '-ngl', '99', '-fa', '1',
           '--cache-type-k', ctk, '--cache-type-v', ctv,
           '--temp', '0', '--seed', '42', '--no-display-prompt']
    t0 = time.time()
    try:
        pr = subprocess.run(cmd, capture_output=True, text=True, timeout=t, env=ENV)
        return pr.returncode, pr.stdout, pr.stderr, round(time.time()-t0,1)
    except subprocess.TimeoutExpired as e:
        return -99, (e.stdout or b'').decode() if isinstance(e.stdout, bytes) else (e.stdout or ''), 'TIMEOUT', round(time.time()-t0,1)

def prompt_tokens_from_stderr(err):
    # llama.cpp timings: "prompt eval time = ... ms /  NNN tokens"
    m = re.findall(r'prompt eval time\s*=.*?/\s*(\d+)\s*tokens', err)
    if m: return int(m[-1])
    m = re.findall(r'n_p_eval\s*=\s*(\d+)', err)
    return int(m[-1]) if m else None

def vram():
    pr = subprocess.run("/opt/rocm/bin/rocm-smi --showmeminfo vram 2>/dev/null | grep -i 'GPU\\[0\\]' ", shell=True, capture_output=True, text=True)
    return pr.stdout.strip()[:200]
