#!/usr/bin/env python3
import os, sys
_VENV = os.path.expanduser('~/torch211-venv/bin/python')
if os.path.realpath(sys.prefix) != os.path.realpath(os.path.expanduser('~/torch211-venv')):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)])
"""FP8-2000 campaign session 3, A1: build the eval-callback activation capture tool
against ~/wave4-llama (in-tree libllama + ggml), then capture activation reservoirs
for Qwen4 (UD-Q4_K_M GGUF) and Glimmer (Particle Q3_K_M GGUF) on the RX 9070 XT."""
import subprocess, time, os
t0 = time.time()
def hb(m): print(f'[{time.time()-t0:8.1f}s] {m}', flush=True)
def run(cmd, tmo=1200, env=None):
    e = dict(os.environ); e.update(env or {})
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=tmo, env=e)
    return p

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
};
static std::unordered_map<std::string, Entry*> entries;
static std::vector<std::string> order;
static std::unordered_set<std::string> fullsave_pending;
static std::unordered_set<std::string> fullsave_done;
static std::string out_prefix;
static const size_t RES_CAP = 16384;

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
  Entry* e = entries[name];
  if (!e){ e = new Entry(); e->rng_state = 0x51ab3ULL + (uint64_t)order.size()*0x9e3779b97f4a7c15ULL; entries[name]=e; order.push_back(name); }
  e->calls++; e->type = ggml_type_name(t->type);
  for (int i=0;i<4;i++) e->ne[i]=t->ne[i];
  e->contig = ggml_is_contiguous(t);
  const bool want_full = fullsave_pending.count(name) && !fullsave_done.count(name);
  std::vector<float>* fullvec = nullptr;
  if (want_full){ fullvec = new std::vector<float>(); fullvec->reserve((size_t)ggml_nelements(t)); }
  int64_t total = ggml_nelements(t);
  int64_t step = 1; int64_t start = 0;
  if (total > (1<<22) && !want_full) { step = total / (1<<22) + 1; start = (int64_t)(splitmix(e->rng_state) % (uint64_t)step); }
  const size_t ts = ggml_type_size(t->type);
  int64_t idx = 0;
  for (int64_t i3=0;i3<t->ne[3];i3++) for(int64_t i2=0;i2<t->ne[2];i2++) for(int64_t i1=0;i1<t->ne[1];i1++){
    const uint8_t* row = data + i3*(int64_t)t->nb[3] + i2*(int64_t)t->nb[2] + i1*(int64_t)t->nb[1];
    for (int64_t i0=0;i0<t->ne[0];i0++, idx++){
      if (!want_full && step>1 && ((idx-start)%step)!=0) continue;
      size_t off = (size_t)(i0*(int64_t)t->nb[0]);
      if (!is_host && off + ts > nbytes) { e->walk_skip++; continue; }
      float v = read_val(row+off, t->type);
      if (want_full) fullvec->push_back(v);
      e->total++;
      if (std::isnan(v)){ e->nans++; continue; }
      if (std::isinf(v)){ e->infs++; continue; }
      e->seen_finite++;
      if (v==0.0f) e->zeros++;
      e->sum += v; e->sumsq += (double)v*(double)v;
      if (v<e->mn) e->mn=v; if (v>e->mx) e->mx=v;
      if (e->res.size() < RES_CAP) e->res.push_back(v);
      else { uint64_t j = splitmix(e->rng_state) % e->seen_finite; if (j < RES_CAP) e->res[(size_t)j]=v; }
    }
  }
  if (want_full){
    std::string fn = out_prefix + "_full_" + name + ".f32";
    std::ofstream f(fn, std::ios::binary); f.write((const char*)fullvec->data(), (std::streamsize)fullvec->size()*4); f.close();
    fullsave_done.insert(name);
    printf("FULL SAVED %s (%zu values, ne=[%lld,%lld,%lld,%lld])\n", name.c_str(), fullvec->size(),
      (long long)t->ne[0],(long long)t->ne[1],(long long)t->ne[2],(long long)t->ne[3]); fflush(stdout);
    delete fullvec;
  }
  return true;
}

int main(int argc, char** argv){
  // args: model ngl out_prefix prompt_file full_names_csv n_decode
  const char* model_path = argv[1];
  int ngl = atoi(argv[2]);
  out_prefix = argv[3];
  const char* prompt_file = argv[4];
  std::string fullcsv = argc>5 ? argv[5] : "";
  int n_decode = argc>6 ? atoi(argv[6]) : 24;
  { size_t p=0; while (p<fullcsv.size()){ size_t q=fullcsv.find(',',p); std::string s=fullcsv.substr(p, q==std::string::npos?std::string::npos:q-p); if(!s.empty()) fullsave_pending.insert(s); if(q==std::string::npos) break; p=q+1; } }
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
  for (size_t off=0; off<toks.size(); off+=CH){
    int n = (int)std::min((size_t)CH, toks.size()-off);
    batch.n_tokens = n;
    for (int i=0;i<n;i++){ batch.token[i]=toks[off+i]; batch.pos[i]=pos+i; batch.n_seq_id[i]=1; batch.seq_id[i][0]=0; batch.logits[i]=(off+i==toks.size()-1); }
    if (llama_decode(ctx, batch)!=0){ printf("DECODE FAIL at %zu\n", off); fflush(stdout); return 1; }
    pos += n;
    printf("prefill %d/%zu\n", pos, toks.size()); fflush(stdout);
  }
  for (int d=0; d<n_decode; d++){
    const float* logits = llama_get_logits_ith(ctx, -1);
    int nv = llama_vocab_n_tokens(vocab);
    int best=0; float bv=logits[0]; for (int i=1;i<nv;i++) if (logits[i]>bv){bv=logits[i];best=i;}
    batch.n_tokens=1; batch.token[0]=best; batch.pos[0]=pos; batch.n_seq_id[0]=1; batch.seq_id[0][0]=0; batch.logits[0]=1;
    if (llama_decode(ctx, batch)!=0){ printf("DECODE STEP FAIL %d\n", d); fflush(stdout); break; }
    pos++;
    printf("decode step %d tok %d\n", d, best); fflush(stdout);
  }
  // write reservoir bin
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
  // write stats json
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
      f << " \"" << nm << "\": {\"type\":\"" << e->type << "\", \"ne\":[" << e->ne[0] << "," << e->ne[1] << "," << e->ne[2] << "," << e->ne[3]
        << "], \"calls\":" << e->calls << ", \"total\":" << e->total << ", \"finite\":" << e->seen_finite
        << ", \"zeros\":" << e->zeros << ", \"nans\":" << e->nans << ", \"infs\":" << e->infs << ", \"walk_skip\":" << e->walk_skip
        << ", \"contig\":" << (e->contig?1:0)
        << ", \"min\":" << e->mn << ", \"max\":" << e->mx << ", \"mean\":" << mean << ", \"rms\":" << sqrt(e->seen_finite? e->sumsq/e->seen_finite:0) << ", \"var\":" << var << "}";
    }
    f << "\n}\n"; f.close();
    printf("stats written: %s\n", fn.c_str()); fflush(stdout);
  }
  llama_free(ctx); llama_model_free(model); llama_backend_free();
  printf("CAPTURE DONE\n"); fflush(stdout);
  return 0;
}
'''

PROMPT = """The history of the harbour town began with a lighthouse and a debt. Marta Ellison kept the light for thirty-one years, through storms that took the roof off the customs house and winters that froze the bay solid enough for carts. "You don't keep a light for the ships you can see," she told her apprentice. "You keep it for the ones you can't." When the railway came in 1893, the town argued for a whole summer about whether the station should stand by the water or up on the hill, and in the end they built it by the water and regretted it every flood season for sixty years.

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

WORK = os.path.expanduser('~/fp8cap')
os.makedirs(WORK, exist_ok=True)
os.makedirs(os.path.expanduser('~/fp8-2000-run-out'), exist_ok=True)
with open(f'{WORK}/fp8cap.cpp', 'w') as f: f.write(CPP)
with open(f'{WORK}/prompt.txt', 'w') as f: f.write(PROMPT)
hb('sources written')

SRC = os.path.expanduser('~/wave4-llama/src')
BIN = os.path.expanduser('~/wave4-llama/build/bin')
cmd = (f'g++ -O2 -std=c++17 -I{SRC}/include -I{SRC}/ggml/include {WORK}/fp8cap.cpp -o {WORK}/fp8cap '
       f'-L{BIN} -lllama -lggml -lggml-base -lggml-hip -lggml-cpu '
       f'-Wl,-rpath,{BIN} -Wl,-rpath,/opt/rocm/lib -lpthread 2>&1 | head -40')
p = run(cmd, tmo=600)
print(p.stdout, flush=True)
print('compile rc:', p.returncode, flush=True)
p = run(f'ldd {WORK}/fp8cap 2>&1 | grep -i "not found" | head; echo LDDCHECK-DONE')
print(p.stdout, flush=True)
if not os.path.exists(f'{WORK}/fp8cap'):
    hb('BUILD FAILED - stop'); sys.exit(1)
hb('build ok')

ENV = {'ROCR_VISIBLE_DEVICES': '0', 'TENSILE_AUTO_GSU_ALGO': '1'}
OUT = os.path.expanduser('~/fp8-2000-run-out')

def stream(cmd, tmo=3000, env=None):
    """Run a command relaying stdout lines as they arrive (keeps the agent's
    600 s silence watchdog fed - the binary prints per chunk/step)."""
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
hb('Qwen4 capture start (ngl=18)')
rc = stream(f'cd {WORK} && ./fp8cap "{QWEN}" 18 {OUT}/act_qwen4 {WORK}/prompt.txt "attn_norm-24,ffn_norm-24" 24', tmo=3000, env=ENV)
print('qwen rc:', rc, flush=True)
hb('Qwen4 capture ended')

GLIM = '/mnt/nvme-stage/models/llm/meta-models/Muse-Glimmer-1.5-30B-GGUF/Particle-Muse-Glimmer-1.5-30B-Q3_K_M.gguf'
hb('Glimmer capture start (ngl=99, Q3_K_M)')
rc = stream(f'cd {WORK} && ./fp8cap "{GLIM}" 99 {OUT}/act_glimmer {WORK}/prompt.txt "" 24', tmo=3000, env=ENV)
print('glimmer rc:', rc, flush=True)
hb('Glimmer capture ended')
p = run(f'ls -la {OUT}/act_* 2>/dev/null')
print(p.stdout, flush=True)
hb('DONE')
