#!/usr/bin/env python3
"""Lane1 closeout: final tab notes for all 11 steps."""
import json, time
PH="~/joe-link/hunt-fuzz-phases.json"
d=json.load(open(PH))
def setn(i,state,note):
    d["items"][i]["state"]=state; d["items"][i]["note"]=note
setn(0,"done","Harness proven: per-op TU generator + numpy candidate-semantics CPU grader + name-asserts; smoke (u32 add/mul, pk f16 add, f32 FMA) PASS on all 3 devices; llvm-mc acceptance matrix recorded (job hunt-fuzz-01).")
setn(1,"done","gfx1010 v_dot: NOT EXPOSED - hipcc/llvm-mc reject every dot op + both builtins feature-gated (job 02). Forced whole-kernel execution = ALL ZEROS, independently rerun in job 10 (0/256 nonzero) = Hit 1, BUG (dead instruction).")
setn(2,"done","gfx1010 SDWA+packed: pk int ops exact 0/1M; pk f16 bad 2124 all NaN-involved; SDWA refused by hipcc in all forms (whole-kernel: zero-extends byte, B2/B4 proven, correction scheme exact) = Hit 3 documented.")
setn(3,"done","gfx1010 conversions: f16 RN/RZ, pkrtz, bf16 RN, f16/bf16 widening all exact on finite values (bad_nonan=0 everywhere incl. exhaustive edge); FP8 via HIP library type exact vs saturating convention; NaN-representation diffs only.")
setn(4,"done","gfx1201 v_dot: dot4_i8/u8/iu8 + udot4 ALL execute unsigned x unsigned (uu bad 0/1M, ss bad 1,043,740) = Hit 2; dot8_u4 uu exact; dot2_i16/u16 not supported on RDNA4; sdot4 builtin gated.")
setn(5,"done","gfx1201 SDWA+packed: pk int exact; pk f16 NaN-only diffs (same 2124); SDWA refused by hipcc on RDNA4; dot2_f32_f16 within f32 rounding (tol bad 0).")
setn(6,"done","gfx1201 conversions: all exact on finite values; hardware v_cvt_pk_fp8_f32/bf8 OVERFLOW -> NaN code (>464) while __hip_fp8 saturates to 448 = Hit 5, documented hardware + inter-path inconsistency.")
setn(7,"done","gfx1036 (masked dev2, HSA_OVERRIDE=10.3.6 own process): dot family CORRECT per mnemonic (dot4_i8 ss bad 0, dot2 ss/uu exact, dot8 uu exact, sdot4 works signed); conversions mirror the others (exact finite, NaN-representation only).")
setn(8,"done","Edge corpus: exhaustive f16->f32 (65536) and FP8->f32 (256) bad_nonan=0 on all cards; f32 edge list (denormals, boundaries, Inf/NaN) exact through cvt_f16 RN/RZ; dot edge: 1201 uu 0/432, 1036 ss 0/432 - mirror images.")
setn(9,"done","Confirmation: every anomaly got a minimal repro + independent rerun (dot4-1201 repro x3 runs total; dot4-1010 zeros rerun; FP8 overflow pinpointed 448->7e, 464->7e, 464.1->7f, inf->7f). Classifications: Hit1 bug; Hit2 documented ISA (RDNA4 ISA 2025-04-07 sec.16.10 IU8/NEG) + assembler trap; Hit3/Hit4 documented; Hit5 documented hardware vs saturating library inconsistency. sudot4 signed route not landed (7 builtin signature forms rejected) - open toolchain sub-item in record.")
setn(10,"done","DONE: record-lane1-fuzz.md stands alone. VERDICT: one dead instruction (gfx1010 dot4), one silent semantics trap (gfx1201 dot4 mnemonic -> unsigned IU8), one FP8 inter-path inconsistency; gfx1036 fully correct; all conversions/packed exact on finite values.")
d["updated"]=time.strftime("%Y-%m-%dT%H:%M:%S")
json.dump(d,open(PH,"w"),indent=1)
print("lane1 closeout flips done:", [(i["name"][:28], i["state"]) for i in d["items"]])
