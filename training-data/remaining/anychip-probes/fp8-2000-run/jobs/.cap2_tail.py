MIXED = """The history of the harbour town began with a lighthouse and a debt. Marta Ellison kept the light for thirty-one years, through storms that took the roof off the customs house and winters that froze the bay solid enough for carts. "You don't keep a light for the ships you can see," she told her apprentice. "You keep it for the ones you can't." When the railway came in 1893, the town argued for a whole summer about whether the station should stand by the water or up on the hill, and in the end they built it by the water and regretted it every flood season for sixty years.

In quantization, a scale factor maps a floating point tensor onto a small integer grid. The error introduced by rounding depends on the distribution of the values: heavy-tailed tensors suffer most from a single global scale, because a handful of large outliers stretch the grid and leave the small values with almost no resolution. Per-channel and per-block scaling exist precisely to localise that damage. If x is drawn from a Laplace distribution with scale b, the expected absolute error of a uniform quantizer with step s is approximately s/4 for values well inside the range, but clipping error dominates once the range is exceeded, growing quadratically in the excess. Engineers therefore track three numbers for every tensor: the maximum absolute value, the 99.9th percentile, and the fraction of values that would saturate.

The recipe called for 450 grams of flour, 12 grams of salt, 7 grams of yeast and 310 millilitres of water at 26 degrees. Knead for ten minutes, rest for forty-five, shape, proof for another hour, then bake at 240 degrees for 22 minutes with steam for the first ten. Meanwhile the quarterly report listed revenues of 1,284,000, 973,500 and 2,041,750 against costs of 861,200, 1,105,340 and 998,010, leaving margins that the finance team described as thin but improving. The 47th item on the agenda concerned a bridge inspection: span 212 metres, built 1968, last painted in 2004, rated 6 out of 10 and scheduled for load testing in October.

def merge_sort(items):
    if len(items) <= 1:
        return items
    mid = len(items) // 2
    left = merge_sort(items[:mid])
    right = merge_sort(items[mid:])
    merged = []
    i = j = 0
    while i < len(left) and j < len(right):
        if left[i] <= right[j]:
            merged.append(left[i]); i += 1
        else:
            merged.append(right[j]); j += 1
    return merged + left[i:] + right[j:]

"Are you sure the ferry still runs on Thursdays?" he asked. "It ran last Thursday," she said, "and the Thursday before that. Though the timetable printed in March says otherwise, and the one online says something else again." He laughed and bought two tickets anyway, plus a newspaper, a bag of plums, and a postcard he would never send. The dog, unimpressed, slept through the entire negotiation.

Attention mechanisms compute a weighted average of value vectors, where the weights come from a softmax over scaled dot products between queries and keys. Because the softmax output lies between zero and one and sums to one across the key dimension, its distribution is sharply peaked: most entries are near zero, a few are large, and the maximum is bounded by construction. This makes the post-softmax tensor an unusual quantization target, with a hard floor at zero and a dynamic range set by the sharpness of the distribution rather than by outliers. The residual stream, by contrast, accumulates contributions from every layer and tends to develop a small number of very large channels that persist across tokens, a phenomenon first documented in large decoder models and now routinely handled by keeping those channels in higher precision.

Item one: two brass keys. Item two: a notebook with 88 pages, of which 31 are written on. Item three: a ticket stub dated 14 June 1977. Item four: a photograph of five people standing in front of a building nobody can identify. Item five: 3.14159 written on a card, underlined twice. The inventory continued in this fashion for another nine pages, each entry drier than the last, until the final line, which read simply: item 214: the inventory itself.

When the committee reconvened, the chair summarised the position in three sentences. The budget had been approved at 4.6 million, subject to a review in spring. The northern site was preferred by a margin of seven votes to five, with two abstentions. And the question of the ferry contract, having been deferred four times already, would be settled on Friday week, one way or another, before the clocks changed.
"""

CODE = '''import numpy as np
from dataclasses import dataclass

@dataclass
class Block:
    data: np.ndarray
    scale: float

def quantize_block(x, fmt_max=448.0):
    amax = np.max(np.abs(x))
    if amax == 0:
        return np.zeros_like(x, dtype=np.uint8), 1.0
    s = amax / fmt_max
    q = np.clip(np.round(x / s), -448, 448)
    return q.astype(np.int16), s

class RingBuffer:
    def __init__(self, capacity):
        self.buf = [None] * capacity
        self.head = 0
        self.size = 0
        self.capacity = capacity
    def push(self, item):
        self.buf[self.head] = item
        self.head = (self.head + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)
    def items(self):
        if self.size < self.capacity:
            return self.buf[:self.size]
        return self.buf[self.head:] + self.buf[:self.head]

CONFIG = {
    "model": {"layers": 40, "hidden": 4096, "heads": 32, "kv_heads": 8},
    "train": {"lr": 2e-5, "warmup": 500, "epochs": 3, "batch": 64},
    "paths": {"ckpt": "/mnt/data/ckpt/step-12000.pt", "log": "/var/log/train.log"},
}

$ grep -rn "amax" src/ | head -20
src/scale.rs:41:    let amax = xs.iter().fold(0.0f32, |a, &b| a.max(b.abs()));
src/scale.rs:58:    pub fn update(&mut self, x: &[f32]) { self.hist.push(amax(x)); }
$ cargo test --release 2>&1 | tail -5
test result: ok. 128 passed; 0 failed; 3 ignored; finished in 42.17s

{"timestamp": "2026-11-02T08:14:55Z", "level": "WARN", "msg": "scale stale", "tensor": "blk.17.ffn_up", "age_steps": 812, "amax_then": 0.00312, "amax_now": 0.00407}
{"timestamp": "2026-11-02T08:14:56Z", "level": "INFO", "msg": "step done", "step": 12001, "loss": 2.718281, "grad_norm": 0.913, "lr": 1.98e-5}
{"timestamp": "2026-11-02T08:15:01Z", "level": "ERROR", "msg": "overflow in block", "tensor": "blk.29.attn_q", "clipped": 1048576, "share": 0.00031}

SELECT tensor_name, COUNT(*) AS n, AVG(rel_err), MAX(rel_err) FROM grades WHERE fmt = 'e4m3fn' GROUP BY tensor_name ORDER BY 3 DESC LIMIT 12;
-- blk.10.ffn_gate_exps  4096  0.023940  0.150381
-- blk.24.attn_norm      1024  0.026474  0.311204
-- blk.03.cache_k         512  0.019882  0.088415

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let path = &args[1];
    let bytes = std::fs::read(path).expect("read failed");
    let mut offset: usize = 0;
    while offset + 8 <= bytes.len() {
        let n = u64::from_le_bytes(bytes[offset..offset+8].try_into().unwrap());
        offset += 8 + n as usize;
    }
    println!("scanned {} bytes, final offset {}", bytes.len(), offset);
}
'''

ADV = """8471 0.0034 99120 555.019 12 12 12 12 8471 0.0034 99120 555.019 12 12 12 12 8471 0.0034 99120 555.019 12 12 12 12 8471 0.0034 99120 555.019 12 12 12 12 8471 0.0034 99120 555.019 12 12 12 12 8471 0.0034 99120 555.019 12 12 12 12 8471 0.0034 99120 555.019 12 12 12 12

ZZZZ QQQQ XXXX JJJJ VVVV ZZZZ QQQQ XXXX JJJJ VVVV ZZZZ QQQQ XXXX JJJJ VVVV ZZZZ QQQQ XXXX JJJJ VVVV !!!! ???? #### $$$$ %%%% &&&& **** ++++ ==== ~~~~ ^^^^ |||| \\\\ //// .... ,,,, ;;;; :::: ZZZZ QQQQ XXXX JJJJ VVVV !!!! ???? #### $$$$ %%%% &&&& **** ++++ ====

xqvjzkq wmpbfj thzzq qxwjv kzbpq fjqwx vzkqmp bfhjzz qwxvk zbpqfj qwxvzk mpbfhj zzqwxv kzbpqf jqwxvk zbpqfj qwvxzk mpbfhj zzqwxv kzbpqf jqwxvk zbpqfj qwxvzk mpbfhj zzqwxv kzbpqf jqwxvk zbpqfj qwxvzk mpbfhj zzqwxv kzbpqf jqwxvk

3.14159265358979323846264338327950288419716939937510582097494459230781640628620899862803482534211706798214808651328230664709384460955058223172535940812848111745028410270193852110555964462294895493038196 2.71828182845904523536028747135266249775724709369995957496696762772407663035354759457138217852516642742746639193200305992181741359662904357290033429526059563073813232862794349076323382988075319525101901

URGENT URGENT URGENT MEMORANDUM MEMORANDUM RE: RE: RE: FY2027-Q4 KPI OKR SLA 99.999% ERR 0xDEADBEEF 0xCAFEBABE 0x8BADF00D SEGFAULT CORE DUMPED STACK TRACE FRAME 0x7FFF5FBFF8A8 0x00007F2A 0xFFFF0000 ABORT ABORT RETRY FAIL RETRY FAIL RETRY FAIL KERNAL PANIC KERNEL PANIC SYNCING VFS: UNABLE TO MOUNT ROOT FS ON UNKNOWN-BLOCK(0,0) EMERGENCY EMERGENCY

na\u00efve fa\u00e7ade r\u00e9sum\u00e9 pi\u00f1ata jalape\u00f1o \u00dcber caf\u00e9 d\u00e9j\u00e0 vu co\u00f6rdinate re\u00eblect na\u00efve fa\u00e7ade r\u00e9sum\u00e9 pi\u00f1ata jalape\u00f1o \u00dcber caf\u00e9 d\u00e9j\u00e0 vu co\u00f6rdinate re\u00eblect
"""

WORK = os.path.expanduser('~/fp8cap')
os.makedirs(WORK, exist_ok=True)
os.makedirs(os.path.expanduser('~/fp8-2000-run-out'), exist_ok=True)
with open(f'{WORK}/fp8cap2.cpp', 'w') as f: f.write(CPP)
for nm, txt in (('mixed', MIXED), ('code', CODE), ('adv', ADV)):
    with open(f'{WORK}/prompt_{nm}.txt', 'w') as f: f.write(txt)
hb('sources + prompts written')

SRC = os.path.expanduser('~/wave4-llama/src')
BIN = os.path.expanduser('~/wave4-llama/build/bin')
cmd = (f'g++ -O2 -std=c++17 -I{SRC}/include -I{SRC}/ggml/include {WORK}/fp8cap2.cpp -o {WORK}/fp8cap2 '
       f'-L{BIN} -lllama -lggml -lggml-base -lggml-hip -lggml-cpu '
       f'-Wl,-rpath,{BIN} -Wl,-rpath,/opt/rocm/lib -lpthread 2>&1 | head -40')
p = run(cmd, tmo=600)
print(p.stdout, flush=True)
print('compile rc:', p.returncode, flush=True)
p = run(f'ldd {WORK}/fp8cap2 2>&1 | grep -i "not found" | head; echo LDDCHECK-DONE')
print(p.stdout, flush=True)
if not os.path.exists(f'{WORK}/fp8cap2'):
    hb('BUILD FAILED - stop'); sys.exit(1)
hb('build ok')

ENV = {'ROCR_VISIBLE_DEVICES': '0', 'TENSILE_AUTO_GSU_ALGO': '1'}
OUT = os.path.expanduser('~/fp8-2000-run-out')

def stream(cmd, tmo=4200, env=None):
    e = dict(os.environ); e.update(env or {})
    p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         text=True, env=e, bufsize=1)
    start = time.time()
    for line in p.stdout:
        print(line, end='', flush=True)
        if time.time() - start > tmo:
            p.kill(); print('STREAM TIMEOUT KILLED', flush=True); break
    p.wait()
    return p.returncode

QWEN = '/mnt/nvme-stage/models/llm/unsloth/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf'
GLIMB = '/mnt/nvme-stage/our-exl3/doors/glimmer/glimmer-baseline-q4km.gguf'

hb('Qwen4 mixed capture start (ngl=18, 256 decode)')
rc = stream(f'cd {WORK} && ./fp8cap2 "{QWEN}" 18 {OUT}/act2_qwen4 {WORK}/prompt_mixed.txt 256', env=ENV)
print('qwen mixed rc:', rc, flush=True)

hb('Glimmer baseline mixed capture start (ngl=30, 256 decode)')
rc = stream(f'cd {WORK} && ./fp8cap2 "{GLIMB}" 30 {OUT}/act2_glimmer_base {WORK}/prompt_mixed.txt 256', env=ENV)
print('glimmer mixed rc:', rc, flush=True)

hb('Qwen4 code capture start (ngl=18, 32 decode)')
rc = stream(f'cd {WORK} && ./fp8cap2 "{QWEN}" 18 {OUT}/act2_qwen4_code {WORK}/prompt_code.txt 32', env=ENV)
print('qwen code rc:', rc, flush=True)

hb('Qwen4 adv capture start (ngl=18, 32 decode)')
rc = stream(f'cd {WORK} && ./fp8cap2 "{QWEN}" 18 {OUT}/act2_qwen4_adv {WORK}/prompt_adv.txt 32', env=ENV)
print('qwen adv rc:', rc, flush=True)

p = run(f'ls -la {OUT}/act2_* 2>/dev/null')
print(p.stdout, flush=True)
hb('DONE')
