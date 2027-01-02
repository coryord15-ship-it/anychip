#!/usr/bin/env python3
import os, sys
_VENV = os.path.expanduser('~/torch211-venv/bin/python')
if os.path.realpath(sys.prefix) != os.path.realpath(os.path.expanduser('~/torch211-venv')):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)])
"""FP8-2000 campaign session 4, step 1: fp8cap2 - per-phase capture variant.

Extends session 3's fp8cap (llama.cpp eval-callback) so that:
 - reservoirs are split by phase: name|P (prefill) and name|D (decode);
 - decode additionally feeds 8 time-ordered window reservoirs name|W0..|W7
   (window = decode-step block, token order preserved at window resolution);
 - a per-decode-step series (amax / rms / n over finite values) is recorded
   per tensor name -> <prefix>.series.json.
Unlocks SCALE #152 (prefill vs decode granularity) and #153 (scale drift over
generation), plus #211/#235 legs. Same prompt, models, offload and
flash-attention setting as session 3's A1 capture for comparability.
Extra captures: Qwen4 with a code-heavy prompt and an adversarial prompt
(#234/#236 legs), 32 decode steps each.
"""
import subprocess, time
t0 = time.time()
def hb(m): print(f'[{time.time()-t0:8.1f}s] {m}', flush=True)
def run(cmd, tmo=1200, env=None):
    e = dict(os.environ); e.update(env or {})
    return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=tmo, env=e)

CPP = r'''
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <cmath>
#include <string>
#include <vector>
#include <unordered_map>
#include <unordered_set>
#include <fstream>

static uint64_t splitmix(uint64_t &x){ x += 0x9e3779b97f4a7c15ULL; uint64_t z=x; z=(z^(z>>30))*0xbf58476d1ce4e5b9ULL; z=(z^(z>>27))*0x94d049bb133111ebULL; return z^(z>>31); }

struct Entry {
  std::vector<float> res;
  uint64_t seen_finite=0, total=0, zeros=0, nans=0, infs=0, walk_skip=0;
  double sum=0, sumsq=0; float mn=INFINITY, mx=-INFINITY;
  uint64_t rng_state=0;
  int calls=0; std::string type; int64_t ne[4]={1,1,1,1}; bool contig=true;
  size_t cap=16384;
};
static std::unordered_map<std::string, Entry*> entries;
static std::vector<std::string> order;
static std::string out_prefix;

static int g_phase = 0;          // 0 prefill, 1 decode
static int g_step = 0;           // decode step index (phase 1)
static int g_ndec = 256;
static const int NWIN = 8;
static uint64_t walk_rng = 0xC0FFEE1234567ULL;

struct StepAcc { float amax=0; double sumsq=0; uint64_t n=0; };
struct StepRec { int step; float amax; double rms; uint64_t n; };
static std::unordered_map<std::string, StepAcc> cur_acc;
static std::unordered_map<std::string, std::vector<StepRec>> series;
static int cur_step = -1;

static void series_flush(){
  if (cur_step < 0) return;
  for (auto& kv : cur_acc){
    StepAcc& a = kv.second;
    if (a.n == 0) continue;
    StepRec r; r.step = cur_step; r.amax = a.amax; r.rms = sqrt(a.sumsq / (double)a.n); r.n = a.n;
    series[kv.first].push_back(r);
  }
  cur_acc.clear();
}

static Entry* get_entry(const std::string& key, size_t cap){
  Entry* e = entries[key];
  if (!e){ e = new Entry(); e->cap = cap; e->rng_state = 0x51ab3ULL + (uint64_t)order.size()*0x9e3779b97f4a7c15ULL; entries[key]=e; order.push_back(key); }
  return e;
}

static void feed_val(Entry* e, float v){
  e->total++;
  if (std::isnan(v)){ e->nans++; return; }
  if (std::isinf(v)){ e->infs++; return; }
  e->seen_finite++;
  if (v==0.0f) e->zeros++;
  e->sum += v; e->sumsq += (double)v*(double)v;
  if (v<e->mn) e->mn=v; if (v>e->mx) e->mx=v;
  if (e->res.size() < e->cap) e->res.push_back(v);
  else { uint64_t j = splitmix(e->rng_state) % e->seen_finite; if (j < e->cap) e->res[(size_t)j]=v; }
}

static float read_val(const uint8_t* p, ggml_type ty){
  switch(ty){
    case GGML_TYPE_F32: { float f; memcpy(&f,p,4); return f; }
    case GGML_TYPE_F16: { uint16_t h; memcpy(&h,p,2); return ggml_fp16_to_fp32(h); }
    case GGML_TYPE_BF16: { uint16_t h; memcpy(&h,p,2); uint32_t u=((uint32_t)h)<<16; float f; memcpy(&f,&u,4); return f; }
    case GGML_TYPE_I32: { int32_t v; memcpy(&v,p,4); return (float)v; }
    default: return 0.0f;
  }
}

static bool cb_eval(ggml_tensor * t, bool ask, void * ud){
  (void)ud;
  if (t->op == GGML_OP_NONE) return false;
  if (ggml_is_quantized(t->type)) return false;
  if (t->type != GGML_TYPE_F32 && t->type != GGML_TYPE_F16 && t->type != GGML_TYPE_BF16) return false;
  std::string name = t->name;
  if (name == "result_output") return false;
  if (ask) return true;
  const bool is_host = ggml_backend_buffer_is_host(t->buffer);
  size_t nbytes = ggml_nbytes(t);
  static thread_local std::vector<uint8_t> buf;
  const uint8_t* data;
  if (is_host) { data = (const uint8_t*)t->data; }
  else { buf.resize(nbytes); ggml_backend_tensor_get(t, buf.data(), 0, nbytes); data = buf.data(); }

  if (g_phase == 1 && g_step != cur_step){ series_flush(); cur_step = g_step; }

  std::string pkey = name + (g_phase==0 ? "|P" : "|D");
  Entry* e = get_entry(pkey, 16384);
  e->calls++; e->type = ggml_type_name(t->type);
  for (int i=0;i<4;i++) e->ne[i]=t->ne[i];
  e->contig = ggml_is_contiguous(t);
  Entry* we = nullptr;
  if (g_phase == 1){
    int win = g_ndec > 0 ? (g_step * NWIN) / g_ndec : 0; if (win >= NWIN) win = NWIN-1;
    we = get_entry(name + "|W" + std::to_string(win), 4096);
    we->calls++; we->type = e->type;
    for (int i=0;i<4;i++) we->ne[i]=t->ne[i];
    we->contig = e->contig;
  }
  StepAcc* sacc = nullptr;
  if (g_phase == 1) sacc = &cur_acc[name];

  int64_t total = ggml_nelements(t);
  int64_t step = 1; int64_t start = 0;
  if (total > (1<<22)) { step = total / (1<<22) + 1; start = (int64_t)(splitmix(walk_rng) % (uint64_t)step); }
  const size_t ts = ggml_type_size(t->type);
  int64_t idx = 0;
  for (int64_t i3=0;i3<t->ne[3];i3++) for(int64_t i2=0;i2<t->ne[2];i2++) for(int64_t i1=0;i1<t->ne[1];i1++){
    const uint8_t* row = data + i3*(int64_t)t->nb[3] + i2*(int64_t)t->nb[2] + i1*(int64_t)t->nb[1];
    for (int64_t i0=0;i0<t->ne[0];i0++, idx++){
      if (step>1 && ((idx-start)%step)!=0) continue;
      size_t off = (size_t)(i0*(int64_t)t->nb[0]);
      if (!is_host && off + ts > nbytes) { e->walk_skip++; continue; }
      float v = read_val(row+off, t->type);
      feed_val(e, v);
      if (we) feed_val(we, v);
      if (sacc && std::isfinite(v)){ float a = fabsf(v); if (a > sacc->amax) sacc->amax = a; sacc->sumsq += (double)v*(double)v; sacc->n++; }
    }
  }
  return true;
}

int main(int argc, char** argv){
  // args: model ngl out_prefix prompt_file n_decode
  const char* model_path = argv[1];
  int ngl = atoi(argv[2]);
  out_prefix = argv[3];
  const char* prompt_file = argv[4];
  int n_decode = argc>5 ? atoi(argv[5]) : 256;
  g_ndec = n_decode;
  std::ifstream pf(prompt_file); std::string prompt((std::istreambuf_iterator<char>(pf)), std::istreambuf_iterator<char>());
  llama_backend_init();
  llama_model_params mp = llama_model_default_params();
  mp.n_gpu_layers = ngl;
  llama_model* model = llama_model_load_from_file(model_path, mp);
  if (!model){ printf("MODEL LOAD FAILED\n"); fflush(stdout); return 1; }
  printf("model loaded: n_layer=%d n_embd=%d\n", llama_model_n_layer(model), llama_model_n_embd(model)); fflush(stdout);
  const llama_vocab* vocab = llama_model_get_vocab(model);
  std::vector<llama_token> toks(prompt.size()+64);
  int n_tok = llama_tokenize(vocab, prompt.c_str(), (int32_t)prompt.size(), toks.data(), (int32_t)toks.size(), true, true);
  if (n_tok < 0){ toks.resize(-n_tok); n_tok = llama_tokenize(vocab, prompt.c_str(), (int32_t)prompt.size(), toks.data(), (int32_t)toks.size(), true, true); }
  toks.resize(n_tok);
  printf("prompt tokens: %d\n", n_tok); fflush(stdout);
  llama_context_params cp = llama_context_default_params();
  cp.n_ctx = 4096; cp.n_batch = 1024; cp.n_ubatch = 256;
  cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
  cp.cb_eval = cb_eval; cp.cb_eval_user_data = nullptr;
  llama_context* ctx = llama_init_from_model(model, cp);
  if (!ctx){ printf("CTX FAILED\n"); fflush(stdout); return 1; }
  llama_batch batch = llama_batch_init(256, 0, 1);
  int pos = 0;
  const int CH = 256;
  g_phase = 0;
  for (size_t off=0; off<toks.size(); off+=CH){
    int n = (int)std::min((size_t)CH, toks.size()-off);
    batch.n_tokens = n;
    for (int i=0;i<n;i++){ batch.token[i]=toks[off+i]; batch.pos[i]=pos+i; batch.n_seq_id[i]=1; batch.seq_id[i][0]=0; batch.logits[i]=(off+i==toks.size()-1); }
    if (llama_decode(ctx, batch)!=0){ printf("DECODE FAIL at %zu\n", off); fflush(stdout); return 1; }
    pos += n;
    printf("prefill %d/%zu\n", pos, toks.size()); fflush(stdout);
  }
  g_phase = 1;
  for (int d=0; d<n_decode; d++){
    g_step = d;
    const float* logits = llama_get_logits_ith(ctx, -1);
    int nv = llama_vocab_n_tokens(vocab);
    int best=0; float bv=logits[0]; for (int i=1;i<nv;i++) if (logits[i]>bv){bv=logits[i];best=i;}
    batch.n_tokens=1; batch.token[0]=best; batch.pos[0]=pos; batch.n_seq_id[0]=1; batch.seq_id[0][0]=0; batch.logits[0]=1;
    if (llama_decode(ctx, batch)!=0){ printf("DECODE STEP FAIL %d\n", d); fflush(stdout); break; }
    pos++;
    if (d % 16 == 0 || d == n_decode-1) printf("decode step %d tok %d\n", d, best);
    fflush(stdout);
  }
  series_flush();
  {
    std::string fn = out_prefix + ".bin";
    std::ofstream f(fn, std::ios::binary);
    uint32_t ne_count = (uint32_t)order.size(); f.write((const char*)&ne_count, 4);
    for (auto& nm : order){
      Entry* e = entries[nm];
      uint16_t nl = (uint16_t)nm.size(); f.write((const char*)&nl, 2); f.write(nm.data(), nl);
      f.write((const char*)&e->total, 8); f.write((const char*)&e->seen_finite, 8);
      uint32_t nr = (uint32_t)e->res.size(); f.write((const char*)&nr, 4);
      f.write((const char*)e->res.data(), (std::streamsize)nr*4);
    }
    f.close();
    printf("bin written: %s (%zu entries)\n", fn.c_str(), order.size()); fflush(stdout);
  }
  {
    std::string fn = out_prefix + ".stats.json";
    std::ofstream f(fn);
    f << "{\n";
    bool first=true;
    for (auto& nm : order){
      Entry* e = entries[nm];
      if (!first) f << ",\n"; first=false;
      double mean = e->seen_finite? e->sum/e->seen_finite : 0;
      double var = e->seen_finite? e->sumsq/e->seen_finite - mean*mean : 0;
      auto esc = [](const std::string& s){ std::string o; for(char c: s){ if(c=='"'||c=='\\') o+='\\'; o+=c; } return o; };
      f << " \"" << esc(nm) << "\": {\"type\":\"" << e->type << "\", \"ne\":[" << e->ne[0] << "," << e->ne[1] << "," << e->ne[2] << "," << e->ne[3]
        << "], \"calls\":" << e->calls << ", \"total\":" << e->total << ", \"finite\":" << e->seen_finite
        << ", \"zeros\":" << e->zeros << ", \"nans\":" << e->nans << ", \"infs\":" << e->infs << ", \"walk_skip\":" << e->walk_skip
        << ", \"contig\":" << (e->contig?1:0)
        << ", \"min\":" << (std::isfinite(e->mn)? e->mn : 0) << ", \"max\":" << (std::isfinite(e->mx)? e->mx : 0)
        << ", \"mean\":" << mean << ", \"rms\":" << sqrt(e->seen_finite? e->sumsq/e->seen_finite:0) << ", \"var\":" << var << "}";
    }
    f << "\n}\n"; f.close();
    printf("stats written: %s\n", fn.c_str()); fflush(stdout);
  }
  {
    std::string fn = out_prefix + ".series.json";
    std::ofstream f(fn);
    f << "{\n";
    bool first=true;
    for (auto& kv : series){
      if (!first) f << ",\n"; first=false;
      auto esc = [](const std::string& s){ std::string o; for(char c: s){ if(c=='"'||c=='\\') o+='\\'; o+=c; } return o; };
      f << " \"" << esc(kv.first) << "\": {\"step\":[";
      bool fi=true; for (auto& r : kv.second){ if(!fi) f << ","; fi=false; f << r.step; }
      f << "], \"amax\":[";
      fi=true; for (auto& r : kv.second){ if(!fi) f << ","; fi=false; f << r.amax; }
      f << "], \"rms\":[";
      fi=true; for (auto& r : kv.second){ if(!fi) f << ","; fi=false; f << r.rms; }
      f << "], \"n\":[";
      fi=true; for (auto& r : kv.second){ if(!fi) f << ","; fi=false; f << r.n; }
      f << "]}";
    }
    f << "\n}\n"; f.close();
    printf("series written: %s (%zu tensors)\n", fn.c_str(), series.size()); fflush(stdout);
  }
  llama_free(ctx); llama_model_free(model); llama_backend_free();
  printf("CAPTURE DONE\n"); fflush(stdout);
  return 0;
}
'''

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
