#!/usr/bin/env python3
"""Battery session 2 — GGUF Layer 0 oracle attempt: call the house
llama.cpp ggml type traits (to_float) on synthetic Q8_0 / Q4_0
blocks and hand-check the dequantized values. Static libs from
the C6 #1795 build (build-static). One attempt; a link wall is a
recorded result, not a retry loop."""
import json, os, subprocess, time

SRC = os.path.expanduser("~/wave4-llama/src")
WORK = os.path.expanduser("~/battery-out/s2/gguf")
os.makedirs(WORK, exist_ok=True)
OUT = os.path.expanduser("~/battery-out")
res = {"boundary": {"tree": "~/wave4-llama/src (house llama.cpp)",
                    "date": time.strftime("%Y-%m-%d %H:%M %Z")}}
def beat(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)
def sh(cmd, timeout=300, cwd=WORK):
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True,
                           timeout=timeout, cwd=cwd)
        return r.returncode, r.stdout + r.stderr
    except subprocess.TimeoutExpired:
        return -9, "TIMEOUT"

rc, out = sh(f"grep -n 'type_traits\\|to_float\\|ggml_type_name' {SRC}/ggml/include/ggml.h | head -25")
res['header_traits'] = out.strip()[:1200]
beat("header traits grepped")

CPP = r"""
#include "ggml.h"
#include <cstdio>
#include <cstdint>
#include <cstring>
static void put_f16(uint16_t* dst, float v) {
  // only exact small values used: 0.5 = 0x3800, 0.25 = 0x3400
  *dst = (v == 0.5f) ? 0x3800 : 0x3400;
}
int main() {
  printf("n_types via names:");
  for (int t = 0; t < 64; t++) {
    const char* n = ggml_type_name((enum ggml_type) t);
    if (n && n[0]) printf(" %d=%s", t, n);
  }
  printf("\n");
  // Q8_0: block = f16 d + 32 x int8  (34 bytes)
  {
    uint8_t blk[34]; put_f16((uint16_t*) blk, 0.5f);
    for (int i = 0; i < 32; i++) blk[2 + i] = (uint8_t)(int8_t)(i - 16);
    float out[32];
    ggml_get_type_traits(GGML_TYPE_Q8_0)->to_float(blk, out, 32);
    printf("Q8_0 d=0.5 qs=-16..15 ->");
    for (int i = 0; i < 8; i++) printf(" %.2f", out[i]);
    printf(" ... last %.2f (expect -8.00 -7.50 -7.00 ... 7.50)\n", out[31]);
  }
  // Q4_0: block = f16 d + 16 bytes nibbles (18 bytes); value = d*(nib-8)
  {
    uint8_t blk[18]; put_f16((uint16_t*) blk, 0.25f);
    for (int i = 0; i < 16; i++) blk[2 + i] = (uint8_t)(i | (i << 4));
    float out[32];
    ggml_get_type_traits(GGML_TYPE_Q4_0)->to_float(blk, out, 32);
    printf("Q4_0 d=0.25 nib=i ->");
    for (int i = 0; i < 8; i++) printf(" %.2f", out[i]);
    printf(" (expect -2.00 -1.75 -1.50 ...)\n");
  }
  return 0;
}
"""
open(os.path.join(WORK, 'oracle.cpp'), 'w').write(CPP)
B = f"{SRC}/build-static/ggml/src"
rc, out = sh(f"g++ -O2 -fopenmp -I{SRC}/ggml/include -I{SRC}/ggml/src oracle.cpp "
             f"{B}/libggml.a {B}/libggml-cpu.a {B}/libggml-base.a "
             f"-o oracle -lm -lpthread -ldl 2>&1 | head -20")
res['link_rc'] = rc
res['link_out'] = out.strip()[:800]
beat(f"link rc={rc}: {out.strip()[:200]}")
if rc == 0:
    rc, out = sh("./oracle 2>&1")
    res['oracle_rc'] = rc
    res['oracle_out'] = out.strip()[:1500]
    beat(f"oracle: {out.strip()[:400]}")

with open(os.path.join(OUT, 's2_gguf_oracle.json'), 'w') as f:
    json.dump(res, f, indent=1)
print(json.dumps(res, indent=1)[:1800], flush=True)
beat("gguf oracle attempt complete")
