#!/usr/bin/env python3
import os, sys
_VENV = os.path.expanduser('~/torch211-venv/bin/python')
if os.path.realpath(sys.prefix) != os.path.realpath(os.path.expanduser('~/torch211-venv')):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)])
"""FP8-2000 session 9: fp8cap3 prompt-class + router-row captures on Qwen4.

fp8cap3 = session 4's fp8cap2 (reservoirs + stats + series) plus:
 - a prefill stream writer: every tensor whose name contains 'moe' with
   4 <= ne[0] <= 512 and ne[1] >= 2 is dumped whole, in call order, to
   <prefix>.stream.bin (router logits/probs rows in token order);
 - a token dump (<prefix>.toks.json: id + piece per prompt token).
Captures: math / multilingual / repetitive / model-generated prompts.
References (prose, code) already exist: act2_qwen4, act2_qwen4_code.
Cells served: INPUT 927/928/929, CALIB 1035/1036/1065/1086, MOE 1382/
1398/1399/1409/1410/1416/1432 (analysis side)."""
import subprocess, time, json
t0 = time.time()
def hb(m): print(f'[{time.time()-t0:8.1f}s] {m}', flush=True)
def run(cmd, tmo=1200, env=None):
    e = dict(os.environ); e.update(env or {})
    return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=tmo, env=e)
def stream(cmd, tmo=4200, env=None):
    e = dict(os.environ); e.update(env or {})
    p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=e, bufsize=1)
    start = time.time()
    for line in p.stdout:
        print(line, end='', flush=True)
        if time.time() - start > tmo:
            p.kill(); print('STREAM TIMEOUT KILLED', flush=True); break
    p.wait(); return p.returncode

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

static float read_val(const uint8_t* p, ggml_type ty);
static std::ofstream g_stream;
static uint64_t g_stream_bytes = 0;
static const uint64_t STREAM_CAP = 400ULL*1024*1024;
static bool stream_wanted(const std::string& name, ggml_tensor* t){
  if (g_phase != 0) return false;
  if (name.find("moe") == std::string::npos) return false;
  if (t->ne[0] < 4 || t->ne[0] > 512) return false;
  if (t->ne[1] < 2) return false;
  return true;
}
static void stream_write(const std::string& name, ggml_tensor* t, const uint8_t* data, bool is_host, size_t nbytes){
  if (!g_stream.is_open() || g_stream_bytes > STREAM_CAP) return;
  int64_t total = ggml_nelements(t);
  uint64_t bytes = 2 + (uint64_t)name.size() + 12 + (uint64_t)total*4;
  if (g_stream_bytes + bytes > STREAM_CAP) return;
  uint16_t nl = (uint16_t)name.size(); g_stream.write((const char*)&nl, 2); g_stream.write(name.data(), nl);
  uint32_t hdr[3] = {(uint32_t)t->ne[0], (uint32_t)t->ne[1], (uint32_t)total};
  g_stream.write((const char*)hdr, 12);
  const size_t ts = ggml_type_size(t->type);
  (void)nbytes; (void)is_host;
  for (int64_t i3=0;i3<t->ne[3];i3++) for(int64_t i2=0;i2<t->ne[2];i2++) for(int64_t i1=0;i1<t->ne[1];i1++){
    const uint8_t* row = data + i3*(int64_t)t->nb[3] + i2*(int64_t)t->nb[2] + i1*(int64_t)t->nb[1];
    for (int64_t i0=0;i0<t->ne[0];i0++){
      float v = read_val(row + (size_t)(i0*(int64_t)t->nb[0]), t->type);
      g_stream.write((const char*)&v, 4);
    }
  }
  g_stream_bytes += bytes;
}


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

  if (stream_wanted(name, t)) stream_write(name, t, data, is_host, nbytes);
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
  { std::string sf = out_prefix + ".stream.bin"; g_stream.open(sf, std::ios::binary); }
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
  { std::string tf = out_prefix + ".toks.json"; std::ofstream tf2(tf);
    tf2 << "[";
    for (int i=0;i<n_tok;i++){
      char buf[256]; int nn = llama_token_to_piece(vocab, toks[i], buf, (int32_t)sizeof(buf), 0, true);
      std::string piece = nn>0 ? std::string(buf, nn) : std::string();
      std::string esc; for(char c: piece){ if(c=='"'||c=='\\') esc+='\\'; if(c=='\n') esc+="\\n"; else if(c>=32||c<0) esc+=c; }
      tf2 << (i?",":"") << "{\"id\":" << toks[i] << ",\"piece\":\"" << esc << "\"}";
    }
    tf2 << "]"; tf2.close(); printf("toks written\n"); fflush(stdout); }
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
  if (g_stream.is_open()){ g_stream.flush(); g_stream.close(); printf("stream bytes: %llu\n", (unsigned long long)g_stream_bytes); fflush(stdout); }
  llama_free(ctx); llama_model_free(model); llama_backend_free();
  printf("CAPTURE DONE\n"); fflush(stdout);
  return 0;
}
'''

MATH = """Solve each problem carefully, showing every step of the arithmetic.
Problem 1: A train travels 247.5 kilometres in 2.75 hours. What is its average speed in kilometres per hour? If it then accelerates by 12.5 percent for the next 1.4 hours, how far does it travel in total?
Problem 2: Compute 1847 x 293. Then divide the result by 17 and give the quotient and remainder. Check: 17 x 31831 = 541127, and 1847 x 293 = 541171, so the remainder should be 44.
Problem 3: A rectangle has area 96.48 square metres and width 7.2 metres. Find its length and perimeter. Length = 96.48 / 7.2 = 13.4 metres. Perimeter = 2 x (13.4 + 7.2) = 41.2 metres.
Problem 4: Evaluate the series S = 1 + 1/2 + 1/4 + 1/8 + ... + 1/1024. The sum of the first 11 terms is 2 - 1/1024 = 1.9990234375.
Problem 5: If 3x + 7 = 25, then x = 6. If x^2 - 5x + 6 = 0, then x = 2 or x = 3. The derivative of x^3 is 3x^2, and the integral of 4x^3 dx is x^4 + C.
Problem 6: A shop sells pencils at $0.35 each and notebooks at $2.75 each. A customer buys 14 pencils and 6 notebooks and pays with a $50 bill. Total cost = 14 x 0.35 + 6 x 2.75 = 4.90 + 16.50 = $21.40. Change = $28.60.
Problem 7: Convert 72 degrees Fahrenheit to Celsius: (72 - 32) x 5/9 = 22.22 degrees. Convert 0.625 to a fraction: 5/8. Convert 3/16 to a decimal: 0.1875, and to a percentage: 18.75%.
Problem 8: The population of a town grows by 4.2 percent per year from 18,540. After one year: 18,540 x 1.042 = 19,318.68. After two years: 19,318.68 x 1.042 = 20,130.07, approximately 20,130 people.
Problem 9: A triangle has sides 5, 12, 13. Since 25 + 144 = 169, it is right-angled. Its area is (5 x 12)/2 = 30. The hypotenuse is 13 and the angle opposite the side of length 12 has sine 12/13 = 0.9231.
Problem 10: Compute the mean, median and standard deviation of 4, 8, 15, 16, 23, 42. Mean = 108/6 = 18. Median = (15+16)/2 = 15.5. The squared deviations are 196, 100, 9, 4, 25, 576, summing to 910, so the variance is 151.67 and the standard deviation is about 12.32.
"""

LANGS = {'LANGFR': "Le renard brun rapide saute par-dessus le chien paresseux. La maison se trouve sur la colline pres de la riviere, et chaque matin le marche ouvre a sept heures avec du pain frais, du fromage et des fruits de saison. Les enfants jouent sur la place pendant que les grands-parents racontent des histoires de la guerre et des annees ou le train arrivait deux fois par semaine. Pour aller a la gare, marchez trois rues, tournez a gauche a la pharmacie et continuez tout droit jusqu'a la grande horloge.", 'LANGDE': 'Der schnelle braune Fuchs springt uber den faulen Hund. Das Haus steht auf dem Hugel in der Nahe des Flusses, und jeden Morgen offnet der Markt um sieben Uhr mit frischem Brot, Kase und Obst der Saison. Die Kinder spielen auf dem Platz, wahrend die Grosseltern Geschichten vom Krieg erahlen und von den Jahren, als der Zug zweimal pro Woche kam. Um zum Bahnhof zu gelangen, gehen Sie drei Strassen weiter, biegen Sie an der Apotheke links ab und gehen Sie geradeaus bis zur grossen Uhr.', 'LANGRU': 'Bystraya korichnevaya lisa pereprygivaet lenivuyu sobaku. Dom stoit na kholme ryadom s rekoi, i kazhdoe utro rynok otkryvaetsya v sem chasov so svezhim khlebom, syrom i sezonnymi fruktami. Deti igrayut na ploshchadi, poka babushki i dedushki rasskazyvayut istorii o voine i o godakh, kogda poezd prikhodil dva raza v nedelyu. Chtoby doiti do vokzala, proidite tri kvartala, povernete nalevo u apteki i idite pryamo do bolshikh chasov.', 'LANGZH': 'Kuai su de zong se hu li tiao guo lan gou. Fang zi zai he bian de shan qiu shang, mei tian zao shang shi chang qi dian kai men, you xin xian de mian bao, nai lao he ji jie shui guo. Hai zi men zai guang chang shang wan, lao ren men jiang zhan zheng de gu shi he huo che yi zhou lai liang ci de na xie nian. Dao huo che zhan, zou san ge jie qu, zai yao dian zuo zhuan, yi zhi zou dao da zhong.', 'LANGJA': 'Subayai chairo no kitsune wa namakemono no inu wo tobikoemasu. Ie wa kawa no soba no oka no ue ni ari, mainichi asa shichiji ni ichiba ga hiraki, yakitate no pan to chiizu to kisetsu no kudamono ga narabimasu. Kodomotachi wa hiroba de asobi, sofu tachi wa sensou no hanashi ya ressha ga shuu ni nido kiteta koro no hanashi wo shimasu. Eki made wa, san burokku aruki, yakkyoku de hidari ni magatte, ookina tokei made massugu susunde kudasai. """'}

CODE = """def merge_sort(items):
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

class TokenBucket:
    def __init__(self, rate, capacity):
        self.rate = rate; self.capacity = capacity
        self.tokens = capacity; self.updated = time.monotonic()
    def allow(self, cost=1.0):
        now = time.monotonic()
        self.tokens = min(self.capacity, self.tokens + (now - self.updated) * self.rate)
        self.updated = now
        if self.tokens >= cost:
            self.tokens -= cost; return True
        return False

# The handler parses the header, checks the signature 0x4C4F47, and reads
# records of the form {uint32 length; uint16 kind; byte payload[length]}.
# Error codes: E_OK=0, E_IO=17, E_PARSE=23, E_FULL=41. Buffer size 65536.
"""

REPET = ("The committee met on Tuesday and the committee approved the budget. " * 24) + "\n" + ("Item 12: two brass keys, item 12: two brass keys, item 12: two brass keys. " * 18) + "\n" + ("aaaa bbbb cccc dddd eeee ffff gggg hhhh " * 30) + "\n" + ("The quick brown fox jumps over the lazy dog. " * 30) + "\n" + ("1 1 1 1 1 1 1 1 2 2 2 2 2 2 2 2 3 3 3 3 3 3 3 3 " * 12)

WORK = os.path.expanduser('~/fp8cap')
os.makedirs(WORK, exist_ok=True)
OUT = os.path.expanduser('~/fp8-2000-run-out'); os.makedirs(OUT, exist_ok=True)
with open(f'{WORK}/fp8cap3.cpp', 'w') as f: f.write(CPP)

PROSE_TXT = """The harbour town of Millbrook kept its records in a blue ledger. In the spring of 1911 the council voted to rebuild the pier, and the clerk recorded every plank, nail, and wage in a careful hand. The fishermen mended their nets along the quay while the gulls circled overhead, and by Michaelmas the new pier stood twenty feet longer than the old, with a lamp at its end that burned whale oil until the gasworks came in 1913. Trade improved. Tea, wool, and salted cod moved through the port in quantities the old ledger had never seen, and the council minutes for that winter record a debate about paving the lower road, tabled twice and finally carried by a single vote."""
MIXED = CODE[:1100] + "\n" + PROSE_TXT + "\n" + CODE[1100:2200] + "\n" + PROSE_TXT + "\n" + CODE[2200:]
SPECIAL = ("<|im_start|>system\nYou are a careful assistant.<|im_end|>\n" * 6) + ("<|im_start|>user\nStatus?<|im_end|>\n<|im_start|>assistant\nNominal.<|im_end|>\n" * 14) + ("<|fim_prefix|>def f(x):<|fim_suffix|>    return x<|fim_middle|>\n" * 8) + ("<|endoftext|>" * 30) + ("<|im_start|>user\nSummarise the ledger.<|im_end|>\n<|im_start|>assistant\nThe pier was rebuilt in 1911.<|im_end|>\n" * 6)

PROMPTS = {'math': MATH, 'code': CODE, 'repet': REPET, 'mixed': MIXED, 'special': SPECIAL}
for lg, txt in LANGS.items():
    PROMPTS[lg.lower()] = txt
for nm, txt in PROMPTS.items():
    with open(f'{WORK}/prompt9_{nm}.txt', 'w') as f: f.write(txt)
hb('sources + prompts written')
SRC = os.path.expanduser('~/wave4-llama/src'); BIN = os.path.expanduser('~/wave4-llama/build/bin')
cmd = (f'g++ -O2 -std=c++17 -I{SRC}/include -I{SRC}/ggml/include {WORK}/fp8cap3.cpp -o {WORK}/fp8cap3 '
       f'-L{BIN} -lllama -lggml -lggml-base -lggml-hip -lggml-cpu '
       f'-Wl,-rpath,{BIN} -Wl,-rpath,/opt/rocm/lib -lpthread 2>&1 | grep -E "error|Error" | head -30')
p = run(cmd, tmo=600); print(p.stdout, flush=True); print('compile rc:', p.returncode, flush=True)
if not os.path.exists(f'{WORK}/fp8cap3'):
    hb('BUILD FAILED - stop'); sys.exit(1)
hb('build ok')
ENV = {'ROCR_VISIBLE_DEVICES': '0', 'TENSILE_AUTO_GSU_ALGO': '1'}
QWEN = '/mnt/nvme-stage/models/llm/unsloth/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf'
# generated-text prompt via llama-cli (greedy-ish long generation)
GEN = f'{WORK}/prompt9_gen.txt'
if not os.path.exists(GEN):
    cli = f'{BIN}/llama-cli'
    if os.path.exists(cli):
        rc = stream(f'cd {WORK} && {cli} -m "{QWEN}" -p "The history of the harbour town began with a lighthouse and a debt." -n 700 --temp 0.7 -ngl 18 --no-display-prompt 2>/dev/null | head -c 20000 > {GEN}.raw; wc -c {GEN}.raw', tmo=1800, env=ENV)
        p = run(f'python3 -c "d=open(\'{GEN}.raw\').read(); open(\'{GEN}\',\'w\').write(d)" ; wc -c {GEN}')
        print(p.stdout, flush=True)
    else:
        hb('llama-cli missing - generated capture will be skipped')
for nm in list(PROMPTS) + ['gen']:
    pf = f'{WORK}/prompt9_{nm}.txt'
    pre = f'{OUT}/cap9_qwen4_{nm}'
    if os.path.exists(pre + '.bin'):
        hb(f'{nm} capture exists - skip'); continue
    if not os.path.exists(pf):
        hb(f'{nm} prompt missing - skip'); continue
    hb(f'Qwen4 {nm} capture start')
    rc = stream(f'cd {WORK} && ./fp8cap3 "{QWEN}" 18 {pre} {pf} 32', tmo=3600, env=ENV)
    print(f'{nm} rc:', rc, flush=True)
p = run(f'ls -la {OUT}/cap9_* 2>/dev/null')
print(p.stdout, flush=True)
hb('DONE')
