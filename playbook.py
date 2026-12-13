#!/usr/bin/env python3
"""playbook.py - the build loop's learned knowledge.

the project owner's ruling (Dec 12, 2026): the tool must know how to do all of this
on its own. Tonight's hipBLASLt gfx1010 stages were run by hand - every
configure failure Joe diagnosed and fixed becomes a rule HERE, so the
conductor's build stage can run the loop itself:

    configure -> read the error -> match a signature -> apply the fix
    -> re-configure. An error with NO matching rule stops the loop and
    reports the exact text. The tool never guesses at an unknown wall.

Rules carry their provenance (when/where each was learned) so a fix is
never applied on folklore.
"""
import re

RULES = [
    {"id": "unsupported-gpu-target",
     "pattern": r"Unsupported GPU target: (gfx[0-9a-z]+)",
     "learned": "Dec 11, 2026, hipblaslt stage B: tensilelite_supported_architectures.cmake:102",
     "fix": {"kind": "patch-worktree",
             "what": "add the target to SUPPORTED_ARCHITECTURES in the worktree copy of "
                     "cmake/tensilelite_supported_architectures.cmake (before a same-family "
                     "entry), then re-configure"}},
    {"id": "hip-package-not-found",
     "pattern": r"Could not find a package configuration file provided by \"hip\"",
     "learned": "Dec 11, 2026, hipblaslt stage C: configure passed the arch gate, died on hip lookup",
     "fix": {"kind": "configure-flag",
             "what": "add -DCMAKE_PREFIX_PATH=<rocm root> (e.g. /opt/rocm-7.2.4) and re-configure"}},
    {"id": "fortran-missing",
     "pattern": r"CMAKE_Fortran_COMPILER:?\s*\n?\s*\S*\s*is not a full path",
     "learned": "Dec 11, 2026, hipblaslt stage D: clients want a Fortran compiler",
     "fix": {"kind": "install-package", "package": "gfortran",
             "what": "apt-get install -y gfortran, then re-configure"}},
    {"id": "blis-missing",
     "pattern": r"Could NOT find BLIS",
     "learned": "Dec 12, 2026, hipblaslt stage E: FindBLIS.cmake via CMakeLists.txt:225",
     "fix": {"kind": "install-package", "package": "libblis-dev",
             "what": "apt-get install -y libblis-dev, then re-configure"}},
    {"id": "lapack-missing",
     "pattern": r"Could NOT find LAPACK",
     "learned": "Dec 12, 2026, hipblaslt stage F: BLIS landed, LAPACK was next in the client dep chain",
     "fix": {"kind": "install-package", "package": "liblapack-dev",
             "what": "apt-get install -y liblapack-dev, then re-configure"}},
    {"id": "hip-header-not-found",
     "pattern": r"fatal error: 'hip/hip_runtime\.h' file not found",
     "learned": "Dec 12, 2026, hipblaslt stage H/I: the origami header-verify target compiles "
                "with the host compiler and no ROCm include path",
     "fix": {"kind": "configure-flag",
             "what": "re-configure with -DCMAKE_CXX_FLAGS=-I<rocm root>/include "
                     "-DCMAKE_C_FLAGS=-I<rocm root>/include, then resume the build"}},
    {"id": "tensilelite-python-dep",
     "pattern": r"ModuleNotFoundError: No module named '(joblib|yaml|msgpack)'",
     "learned": "Dec 12, 2026, hipblaslt stage O/P: TensileLite's logic step runs on the system "
                "python and dies on its first missing module (joblib)",
     "fix": {"kind": "install-package", "package": "python3-joblib",
             "what": "apt-get install -y python3-joblib python3-yaml python3-msgpack (the known "
                     "TensileLite python deps), then resume the build"}},
    {"id": "rocisa-rejects-hipcc",
     "pattern": r"is not a supported toolchain component",
     "learned": "Dec 12, 2026, hipblaslt stage Q/R/S: rocisa's toolchain validator whitelists "
                "amdclang++ on POSIX and rejects the hipcc wrapper script outright",
     "fix": {"kind": "configure-flag",
             "what": "wipe the CMake cache and re-configure with amdclang++ / amdclang as the "
                     "CXX/C compilers (hipcc is a wrapper over amdclang++ - same compiler, "
                     "real name), keeping every other flag"}},
    {"id": "tensile-assembler-toolchain",
     "pattern": r"assembler.*(gfx[0-9a-z]+).*fail|no such arch.*tensile",
     "learned": "Dec 11, 2026, gfx1310 rocBLAS build: Tensile's probe takes clang from ROCM_PATH",
     "fix": {"kind": "environment",
             "what": "point ROCM_PATH at the chosen toolchain root (staging root for targets "
                     "that postdate the stock toolchain) or every arch probe fails silently"}},
    {"id": "tensilelite-mac-signature-drift",
     "pattern": r"takes 4 positional arguments but 6 were given",
     "learned": "Dec 12, 2026, hipblaslt gfx1010 tuning stage 4: FMA_F16_HPA_MAD_MIX kept the "
                "pre-tensilelite 4-arg __call__ while KernelWriterAssembly passes "
                "(writer, tPA, tPB, m, innerUnroll) at all three MAC call sites",
     "fix": {"kind": "patch-worktree",
             "what": "in the worktree copy of the named TensileLite MAC component, change "
                     "__call__(self, writer, m, innerUnroll) to __call__(self, writer, tPA, "
                     "tPB, m, innerUnroll) - the live writer contract; these component bodies "
                     "read writer.tPA/tPB, so the change is behavior-neutral. Proven on "
                     "Components/MAC_F16_HPA.py (FMA_F16_HPA_MAD_MIX). NEXT WALL in that same "
                     "component - its body calling Module.addInst, the pre-rocisa "
                     "string-instruction API - was PORTED in stage 5 (Dec 12, 2026): "
                     "module.add(VFmaMixF32/VMadMixF32(dst=vgpr(cStr), src0=vgpr(aStr), "
                     "src1=vgpr(bStr), src2=vgpr(cStr), vop3=VOP3PModifiers(op_sel=[...], "
                     "op_sel_hi=[1,1,0]), comment=...)) with pool-reference register strings "
                     "(VOP3PModifiers imports from rocisa.container, the classes from "
                     "rocisa.instruction) and SSetPrior in place of Component.Priority. "
                     "PORTING GOTCHA: pool strings must carry EVALUATED integers - rocisa's "
                     "register parser does not evaluate '*' expressions (it keeps only the "
                     "leading factor of each term), so pass 'ValuC+%u' % cidx, never the raw "
                     "cIdxExpr text the string API embedded. The port was verified "
                     "instruction-for-instruction against the old body's expected output. "
                     "KNOWN NEXT WALL after the port: see tensilelite-gsu-checkin-drift"}},
    {"id": "tensilelite-gsu-checkin-drift",
     "pattern": r"checkIn\(\): incompatible function arguments",
     "learned": "Dec 12, 2026, hipblaslt gfx1010 tuning stage 5: with the MAD_MIX port in "
                "place, FP16 (HSS, GlobalSplitU=1) kernel generation dies in the epilogue at "
                "KernelWriterAssembly.py cleanupGlobalWrite - self.vgprPool.checkIn("
                "self.vgprs.coord0) - reached via PersistentLoop -> GSU noLoadLoop -> "
                "closeSumAtLeastUnroll; rocisa's RegisterPool.checkIn in this build takes "
                "(self, start: int) and the call raises TypeError. Reproduced identically "
                "on re-emit; independent of the MAC component (generation had already passed "
                "every MAC call site). Stage 7 root cause: the C++ parameter is size_t "
                "(unsigned) - the failing argument is the -1 not-allocated sentinel in "
                "self.vgprs.coord0, which the GSU no-load path never allocates; nanobind "
                "refuses the negative-to-size_t conversion. The drift pattern is "
                "writer fields defaulting to -1 being checked in unconditionally - the "
                "pre-rocisa Python pool tolerated it, the nanobind pool does not",
     "fix": {"kind": "patch-worktree",
             "what": "FIXED in stage 7 (Dec 12, 2026) - diagnosis first, because the "
                     "error text misleads: rocisa's RegisterPool.checkIn is C++ "
                     "'void checkIn(size_t start)' (rocisa/include/register.hpp:483, "
                     "nanobind-bound at src/register.cpp:86); nanobind renders size_t "
                     "as 'int' in the signature, but a NEGATIVE start fails conversion "
                     "and raises exactly this TypeError (reproduced in isolation: "
                     "checkIn(-1) on a fresh pool raises the byte-identical error; "
                     "checkIn of any non-negative int - valid, never-checked-out, "
                     "beyond-size, cross-pool, on a deepcopy - all succeed). Root "
                     "cause: StateVgprs fields (KernelWriter.py ~line 641) default to "
                     "-1 = not-allocated (coord0, coord1, cinRowPtr, coutRowPtrD, "
                     "addrD, addrC, addrBias, the storeRemap* set), and the GSU "
                     "no-load path never allocates the global-write coordinate/row-"
                     "pointer registers, so they are still -1 when cleanupGlobalWrite "
                     "releases them UNCONDITIONALLY. The function already guards its "
                     "other -1 fields the correct way (coutRowPtrE/Bias/Gate, addrE, "
                     "addrScale*): 'if self.vgprs.X != -1: checkIn(X)'. The fix "
                     "extends exactly that idiom to every unconditional checkIn of a "
                     "-1-defaulted field in cleanupGlobalWrite (coord0, coord1, "
                     "storeRemapLW/LR/Coord0/Coord1/OffsetCoord1, cinRowPtr, "
                     "coutRowPtrD, addrD, addrC, and the addrBias condition) - "
                     "KernelWriterAssembly.py, worktree only; full diff on the box "
                     "at ~/stage7_patch.diff. Verified: re-emission of the attempt4 "
                     "GSU seed runs through cleanupGlobalWrite with ZERO checkIn "
                     "TypeErrors (the Stage 5 frame no longer raises). KNOWN NEXT "
                     "WALL (stage 7, NOT this bug): all 3 kernels then fail to build "
                     "in rocisa's graph pass - 'ERROR: negative regIdx detected! "
                     "regContainer: v-1 / instruction: v_sub_nc_u32 v9, v-1, s8' -> "
                     "'GPR index out of range (negative regIdx)' (rocisa/src/pass/"
                     "graph.cpp:161-164), i.e. the GSU epilogue emits an instruction "
                     "whose VGPR operand is a never-allocated (-1) register field. "
                     "Proven independent of the checkIn patch (a guard-only variant "
                     "without the idiom's reset-to--1 lines fails byte-identically); "
                     "it is a different subsystem (GSU operand setup) and its own "
                     "decision-sized step. ROUTE-AROUND OUTCOME (stage 6, Dec 12, "
                     "2026): flipping the seed to GlobalSplitU: 0 does NOT emit for "
                     "this seed class - the logic stamp (--check-all) still validates "
                     "Keep 3/3, but create-library's assignDerivedParameters "
                     "(Solution.py) rejects every solution with 'Either GlobalSplitU "
                     "or a persistent TileProcessingStrategy must be enabled': the "
                     "attempt4 HSS solutions carry no TileProcessingStrategy field "
                     "(non-persistent by default), so GSU is load-bearing for them. "
                     "A non-GSU variant needs a persistent-strategy (StreamK/"
                     "DataParallel) seed geometry - a new decision, not a field flip. "
                     "Per the project owner's Dec 12 07:31 priority change the WRITER FIX is "
                     "attempted first and the non-GSU route-around is the standing "
                     "fallback; the derived seed is preserved on the box at "
                     "~/stage6-fp16-seed-nongsu/. STAGE 8 OUTCOME (Dec 12, 2026): "
                     "the negative-regIdx wall behind this one is fully traced - "
                     "see tensilelite-valu-sourceswap-storevgprs-gap"}},
    {"id": "tensilelite-valu-sourceswap-storevgprs-gap",
     "pattern": r"negative regIdx detected|GPR index out of range \(negative regIdx\)",
     "learned": "Dec 12, 2026, hipblaslt gfx1010 tuning stage 8: the Stage 7 graph-pass "
                "wall is traced end to end. The bad instruction (v_sub_nc_u32 v9, v-1, s8) "
                "is emitted at AsmAddressCalculation.py:410 in emitScaleToBpe - the Bias "
                "branch computing addrBiasVgpr = (coord - WorkGroup*MacroTile) * BPE, the "
                "thread's within-tile output coordinate scaled to a byte offset into the "
                "bias vector. Its source operand is AddrCalculation.coord{0,1}Vgpr, a "
                "snapshot of KernelWriter StateVgprs coord0/coord1 - the thread's flattened "
                "output-element coordinates (coord = tid*VectorWidth + WorkGroup*MacroTile), "
                "allocated ONLY by the ComputeStoreVgprs component family "
                "(ComputeStoreVgprsVALU.__call__ sets writer.vgprs.coord0/coord1 = tid0/tid1; "
                "invoked via KernelWriterAssembly.computeStoreVgprs <- "
                "notLocalSplitUGlobalWriteIndices <- closeSumAtLeastUnroll). Instrumented "
                "proof (sitecustomize wraps in the create-library workers): "
                "Component.ComputeStoreVgprs.find(writer) returns None for this kernel - "
                "the attempt4 solutions carry EnableMatrixInstruction=False AND "
                "SourceSwap=true (seed yaml lines 252/466/680), and NO implementation "
                "matches that pair: ComputeStoreVgprsVALU requires SourceSwap=False, "
                "ComputeStoreVgprsMFMA/MFMASwap require EnableMatrixInstruction=True. "
                "KernelWriterAssembly.computeStoreVgprs guards with 'if component:', so "
                "the missing component is a SILENT no-op - generation proceeds with "
                "coord0/coord1 at their -1 not-allocated sentinel until rocisa's graph "
                "pass rejects the first instruction that consumes one. do['PostLoop'] is "
                "True and computeStoreVgprs IS entered on the failing path; the selection "
                "is what fails, not a skipped branch. The gap bites ANY VALU+SourceSwap "
                "kernel, GSU or not - the GSU epilogue's bias load is merely the first "
                "consumer to reach the graph pass",
     "fix": {"kind": "stop-and-report",
             "what": "STOP - do not invent a ComputeStoreVgprsVALUSwap by analogy. "
                     "Stage 8 judgment, evidence-based: the MFMA -> MFMASwap diff proves "
                     "SourceSwap changes store-coordinate thread math NON-mechanically "
                     "(a different Serial remainder/divide decomposition and wave "
                     "coordination, entangled with MI wave layout: MIBShape, MIWaveTile, "
                     "MIOutputVectorWidth), and the VALU decomposition (Serial / "
                     "SubGroup0, VectorWidthA/B scales) differs from both - so the "
                     "correct VALU-swap coordinate derivation cannot be established "
                     "from in-tree evidence. A guessed derivation assembles clean and "
                     "writes C/D/bias to wrong addresses SILENTLY. Decision-sized "
                     "options for the project owner: (i) commission a derived VALU-swap store-vgpr "
                     "component WITH an on-card addressing proof as its gate, "
                     "(ii) a SourceSwap=False seed geometry (seed-side; changes the "
                     "tuned solution - the Stage 6 lesson applies), or (iii) hold "
                     "FP16 with FP32 verified. Full trace: stage8-gsu-register-trace.md "
                     "STAGE 9 OUTCOME (Dec 12, 2026): the project owner picked (i); the derived "
                     "component ComputeStoreVgprsVALUSwap was written (the VALU body "
                     "re-keyed to SourceSwap=True; derivation: every VALU store-side "
                     "consumer is swap-blind and SourceSwap's only VALU-side effect "
                     "is the global-read pattern exchange in ShiftVectorComponents) "
                     "and the 4-combination selection matrix passes. The on-card "
                     "addressing proof FAILED on a pre-existing, swap-independent "
                     "defect - bit-identical (SubGroup0, SubGroup1) output "
                     "displacement with the original VALU class - see "
                     "tensilelite-valu-subgroup-displacement. The FP16 tail stays "
                     "gated off until that defect is fixed. Full record: "
                     "stage9-valu-swap-component.md"}},
    {"id": "tensilelite-valu-half-gsu-batch-refusal",
     "pattern": r"Generating kernel source resulted in error 3|half requires at least two elements per batch",
     "learned": "Dec 12, 2026, hipblaslt gfx1010 tuning stage 9: create-library's "
                "'Generating kernel source resulted in error N' reports "
                "states.overflowedResources (KernelWriter.py). Register-budget "
                "overflow codes are {1,2,4,6} (judgeRegisterBudget); code 3 is NOT "
                "one of them. Code 3 is set at Components/GSU.py:1006 and its twin "
                "KernelWriterAssembly.py:22589: 'WARNING: half requires at least "
                "two elements per batch' - when a non-MI (VALU) kernel with "
                "DataType Half/BFloat16 reaches the GSU global-write batching with "
                "numElementsPerBatch <= 1, the writer refuses rather than generate. "
                "attempt4 sol1/sol3 (MacroTile 8x8 over 64 threads = 1 element per "
                "thread) hit it; sol2 (16x16 = 4 per thread) does not. In this seed "
                "format MacroTile is DERIVED (WorkGroup x ThreadTile): halving the "
                "WorkGroup halves the derived MacroTile and changes nothing - the "
                "lever is ThreadTile (elements per thread). Swap-independent "
                "writer limitation, unmasked in stage 9 because generation of the "
                "attempt4 seed got past the stage 8 wall for the first time",
     "fix": {"kind": "route-around",
             "what": "Raise the per-thread element count in the seed geometry "
                     "(ThreadTile >= 2 on the flat dimension) so "
                     "numElementsPerBatch >= 2; the kernel then generates. A "
                     "writer fix (a 1-element batch path) is upstream-scale "
                     "work, not attempted in stage 9"}},
    {"id": "tensilelite-valu-single-element-fragment-base",
     "pattern": r"expected absolute expression",
     "learned": "Dec 12, 2026, hipblaslt gfx1010 tuning stage 9: amdclang++ "
                "rejects generated VALU FP16 kernels with 'error: expected "
                "absolute expression' at a ds_read_u16 whose destination is "
                "v[vgprValuA_X0_I0+0] or v[vgprValuB_X0_I0+0]. Cause: when an "
                "operand's per-thread fragment has exactly 1 element along the "
                "tile dimension (ThreadTile entry 1 on that side), the local-read "
                "writer omits the '.set vgprValu{A,B}_X0_I0_BASE, ...' definition "
                "but still emits uses of the symbol. ThreadTile [2,1] breaks the "
                "B side, [1,2] breaks the A side, [1,1] breaks both (masked in "
                "attempt4 by the error-3 refusal, which aborts generation before "
                "assembly). ThreadTile [2,2] generates and assembles clean",
     "fix": {"kind": "route-around",
             "what": "Use ThreadTile >= 2 on both sides for VALU FP16 seed "
                     "geometries until the writer's BASE-define emission is "
                     "fixed upstream; do not hand-patch generated assembly"}},
    {"id": "tensilelite-valu-subgroup-displacement",
     "pattern": r"subgroup displacement|displaced by \(SubGroup0, SubGroup1\)|store collapse",
     "learned": "Dec 12, 2026, hipblaslt gfx1010 tuning stages 9-10 "
                "(result-level signature - it appears in probe output and "
                "reports, not build logs): VALU GSU kernels generated from the "
                "attempt4 FP16 seed geometry family (ThreadTile [2,2] variants "
                "that emit and assemble clean) RUN on the 5700 XT but write "
                "wrong addresses. Stage 9 read it as a uniform displacement by "
                "(SubGroup0, SubGroup1); stage 10's full-buffer censuses "
                "CORRECTED that: it is a STORE COLLAPSE - exactly 512 distinct "
                "addresses are written at 64^3 for every algorithm and every "
                "problem shape tried, each written address holding the LAST "
                "batch element's value (at 64^3 algo0, dest (tid0, tid1+8b) "
                "holds the true value of (tid0+16, tid1+8b+4)); the other "
                "batch addresses are never written. PROVEN swap-independent "
                "(SourceSwap=false control is bit-identical), "
                "component-independent (the stage 9 VALUSwap component is "
                "exonerated), wave-size-independent (a WavefrontSize=64 "
                "rebuild fails byte-identically), and NOT in the host launch, "
                "the .dat, the workspace/PostGSU leg (workspaceSize=0, "
                "workspace census all-zero), the WGMXCC remap (inert), or "
                "workGroupMapping/magicDivAlg (identical in the exact FP32 SS "
                "control). The writer's EDGE (masked) store-batch variant "
                "forms all four element addresses correctly (commented .s: "
                "coord0 += d0*SG0, coord1 += d1*SG1, rowPtr advance per d1 "
                "step, four distinct clipped addresses); the NON-EDGE "
                "optSingleColVgpr/optSrdIncForRow variant differentiates the "
                "batch only via one shared address VGPR + an immediate offset "
                "+ an SRD descriptor advance, and that seam is where the "
                "collapse lives (an external blind panel converged on the "
                "same NonEdge seam). The single wrong term inside that "
                "emission was NOT proven in stage 10 - the candidate SRD "
                "row-advance multiplier could not be discriminated from an "
                "ordering/hoisting defect with the instruments that work on "
                "this box (rocprofv3 kernel trace segfaults on this library) "
                "- so no fix was attempted. STAGE 11 CORRECTION (Dec 12, "
                "2026, rocgdb dynamic trace on the real card): the NonEdge "
                "store-batch addressing is CORRECT and the collapse model "
                "is REFUTED. rocgdb breakpoints at the MT32x8 kernel's four "
                "buffer_store_dword PCs show v11 = j*256 + i*4 bytes "
                "(correct), the SRD descriptor base = D exactly, and the "
                "advance s16 += StrideD1J(64, measured in s42) x 16 = 1024 "
                "bytes in effect at the second pair - the edge path's x4 "
                "(elements) and the NonEdge x16 (bytes) are the same +256 "
                "elements; there is no factor-of-4 error. All four stores "
                "execute and land at their design addresses. The defect is "
                "in the VALUES: at the GW block entry the MAC accumulator "
                "registers are (1029.0, 0, 0, 0) per thread (64^3 census, "
                "A=identity) - accumulators 1-3 are exactly zero and "
                "accumulator 0 holds the product of the thread's LAST tile "
                "element (d0=+16, d1=+4), so slot (0,0) receives element "
                "(16,4)'s value and the other three slots receive zeros. "
                "The census 'collapse' and the advance-ladder dose-response "
                "are fully explained by the zero-valued stores 2-4 "
                "overwriting other threads' (0,0) cells as the advance "
                "constant changes. The defect lives in the VALU "
                "fragment/MAC accumulation for the 2x2 thread tile (three "
                "of four element products never accumulate; the fourth "
                "lands in accumulator register 0), UPSTREAM of the store "
                "batch and of the stage 9 ComputeStoreVgprs component. "
                "Working trace recipe on this library: rocgdb 16.3 "
                "batch, pending breakpoint on the full kernel name, "
                "address breakpoints computed from the entry PC with "
                "unsigned-long-long casts, ONE breakpoint class at a time "
                "(concurrent patching can SIGBUS a wavefront; hardware "
                "watchpoints crash gdb itself). rocprofv3 kernel trace "
                "still segfaults. Full record: "
                "stage11-instruction-trace.md. Full records: "
                "stage9-valu-swap-component.md, "
                "stage10-subgroup-displacement-fix.md, "
                "stage11-instruction-trace.md. STAGE 12 RESOLUTION "
                "(Dec 12, 2026): the wrong term is in "
                "Components/LocalRead.py, LocalReadVALU.__call__ (non-dot2 "
                "path). The MAD_MIX MAC consumes each FP16 fragment as ONE "
                "register whose low/high halves are the two tile elements "
                "(op_sel selection). LocalReadVALU emitted both elements "
                "as plain ds_load_u16 reads: the destination index "
                "advances by blockWidth (0.5) and is rendered with %u, "
                "truncating back to the same register, and ds_load_u16 "
                "zero-extends, so the second read clobbered the first and "
                "the high half stayed zero - fragment (0, element1) for "
                "both operands, C[0] = the (1,1) product, C[1..3] = 0, "
                "exactly the traced accumulators. rocisa already provides "
                "the hi-half load (DSLoadD16HIU16 / ds_load_u16_d16_hi, "
                "selected via MemoryInstruction.getInst(highBits=1)); the "
                "LocalRead path never asked for it. FIX (worktree "
                "LocalRead.py, +14/-2): on the non-dot2 path with "
                "blockWidth == 0.5, consecutive reads pair into one "
                "register - even element index = plain load at register "
                "elemIdx//2, odd = getInst(highBits=1). VERIFIED: stage 9 "
                "proof suite PROBE_FAILS 33 -> 0 (after the harness "
                "bias-term correction in hipblaslt-bias-m-direction), "
                "production install rebuilt with the fixed writer (FP32 "
                ".co byte-identical, re-verified to stage 3's exact "
                "errors), ThreadTile [2,2] FP16 seed set exact end-to-end "
                "against the rebuilt install. Full record: "
                "stage12-valu-mac-accumulator-fix.md",
     "fix": {"kind": "patch",
             "what": "FIXED in the worktree (stage 12): "
                     "Components/LocalRead.py LocalReadVALU.__call__ "
                     "pairs sub-register fragment reads into one register "
                     "(plain load = low half, getInst(highBits=1) D16_HI "
                     "load = high half) when blockWidth == 0.5 on the "
                     "non-dot2 VALU path. Do NOT touch the "
                     "GlobalWriteBatch.py store batch or the stage 9 "
                     "VALUSwap component for this symptom - both are "
                     "exonerated by the stage 11 trace. If the symptom "
                     "reappears on another arch or config, first check "
                     "whether the fragment's second element read is a "
                     "plain zero-extending load where the D16_HI variant "
                     "belongs"}},
    {"id": "hipblaslt-bias-m-direction",
     "pattern": r"bias\[i\]|bias on M direction|bias vector on M",
     "learned": "Dec 12, 2026, hipblaslt gfx1010 tuning stage 12 "
                "(result-level): in this ROCm 7.2.4 hipBLASLt/TensileLite "
                "stack the BIAS epilogue vector is the M-direction "
                "vector: length M, added as bias[row] (bias[s*M+i], "
                "bias_stride = M), per AMD's own reference in "
                "clients/tests/src/fast_check_gtest.cpp in the same tree. "
                "TensileLite ProblemType UseBias is a DIRECTION field "
                "(SolutionStructs/Problem.py: '=1 support bias vector on "
                "M direction, =2 on N direction, =3 on both'); the "
                "hipBLASLt host sets it from a bool (tensile_host.cpp "
                "setUseBias(prob.bias != nullptr)) and solution matching "
                "is exact on it, so production logic carries UseBias: 1 "
                "(a UseBias: 2 logic library returns algos=0 for the "
                "host's problem - measured). A harness that encodes the "
                "per-column convention (bias[col]) reports structured "
                "mismatches against a CORRECT kernel: got-want = "
                "bias[row]-bias[col] exactly, with elements where "
                "(row mod 64) == (col mod 64) exact. The stage 3 FP16 "
                "probe harness carried that wrong reference term from "
                "its creation; stage 12 corrected the single term "
                "(bias[j] -> bias[i]) with the cases, patterns, and "
                "exact-equality criterion unchanged. Lesson: when a "
                "residual error is a clean separable function of the "
                "indices, suspect the reference's convention before the "
                "kernel, and settle conventions from the vendor's own "
                "in-tree reference implementation.",
     "fix": {"kind": "harness-correction",
             "what": "Write GEMM+bias references for this stack as "
                     "D[i,j] = sum + bias[i] (M-direction, length M) and "
                     "cite fast_check_gtest.cpp when a harness "
                     "disagrees. Do not 'fix' a kernel to match a "
                     "per-column bias reference"}},
]


# ---------------------------------------------------------------------------
# The rest of what the tool must know - consolidated Dec 12, 2026 on
# the project owner's catch ("only 8 rules? seems short"). Before this, the knowledge
# lived scattered across gotchas.yaml, lib_build.py, and session notes.
# The playbook is now the ONE base the conductor consults.
# ---------------------------------------------------------------------------

RUNTIME_GOTCHAS = [
    {"id": "rocsparse-null-temp",
     "fact": "ROCm 7.2.4 staged rocSPARSE SpMV reports bufsz=0 but rejects a nullptr temp "
             "buffer; always allocate max(bufsz, 4096).",
     "source": "Dec 11, 2026, doctor smoke iteration"},
    {"id": "gfx1010-override-block",
     "fact": "NEVER apply HSA_OVERRIDE_GFX_VERSION to gfx1010 - it faults with a memory "
             "aperture violation.",
     "source": "5700 XT project record"},
    {"id": "gfx1036-needs-override",
     "fact": "gfx1036 (Ryzen iGPU) needs HSA_OVERRIDE_GFX_VERSION=10.3.0 for rocBLAS SGEMM; "
             "native segfaults. Its from-source rocBLAS lives in a side prefix.",
     "source": "Dec 11, 2026, iGPU project"},
    {"id": "igpu-big-load-freeze",
     "fact": "Loads of ~20B+ models with iGPU placement froze the box solid (3x). Never "
             "place big loads on the iGPU while anything important is live.",
     "source": "Dec 11, 2026, Q-series"},
    {"id": "hipblaslt-heuristic-api-724",
     "fact": "ROCm 7.2.4 hipBLASLt: AlgoGetHeuristic takes a hipblasLtMatmulPreference_t; "
             "compute enums are HIPBLAS_COMPUTE_32F / HIPBLAS_COMPUTE_32I; int8 needs "
             "int32 alpha/beta or results are silently wrong.",
     "source": "Dec 11, 2026, dtype probes"},
    {"id": "hipblaslt-extops-accum",
     "fact": "hipBLASLt's extop assembly generator (layer norm / softmax / amax) emits "
             ".amdhsa_accum_offset - a gfx90a+ CDNA directive - even for gfx1010, which has "
             "no accumulator registers. RDNA1 builds set HIPBLASLT_ENABLE_EXTOPS=OFF; the "
             "core GEMM library is unaffected. Recorded as a named gap, not a silent cut.",
     "source": "Dec 12, 2026, hipblaslt stages T-V"},
    {"id": "absence-is-not-a-bad-pick",
     "fact": "A missing TensileLibrary .dat for an arch means the library was never built "
             "for it (absence), which is a different verdict from a slow kernel pick.",
     "source": "Dec 11, 2026, detector rounds 1-2"},
]

DONOR_PATTERNS = [
    {"library": "rocblas", "target": "gfx1010", "donor": "navi10 (in-tree logic)",
     "status": "PROVEN Dec 10, 2026 - exact, ~5.5 TF FP16 ceiling with adapted logic"},
    {"library": "rocblas", "target": "gfx1036", "donor": "navi21 logic adapted, real device id",
     "status": "PROVEN Dec 11, 2026 - SGEMM exact, max error 0"},
    {"library": "rocblas", "target": "gfx1310", "donor": "navi31 logic adapted + staging LLVM",
     "status": "PROVEN Dec 11, 2026 - build-verified, PR #17721"},
    {"library": "hipblaslt", "target": "gfx1310", "donor": "navi31-class + staging LLVM",
     "status": "pattern on file from the gfx1310 work"},
    {"library": "hipblaslt", "target": "gfx1010", "donor": "NONE EXISTS - donor road proven closed",
     "status": "Dec 12, 2026: build system fully conquered (configure + all host code compiles, "
               "extops OFF for the CDNA accum directives), but hipBLASLt ships ZERO gfx1010 logic "
               "and every shipped solution in all 3,442 logic YAMLs is matrix-instruction based; "
               "rocRoller is a clients/testing feature, not a library kernel provider. Logic "
               "files are tuner-generated (~100-field solution dicts). Remaining road: seed "
               "non-matrix candidate solutions and run Tensile's benchmark flow on the card - "
               "a project of its own, not a build step."},
]

PROBE_RULES = [
    {"id": "cross-card-grading",
     "fact": "The card being tested never grades its own homework: another device or a CPU "
             "anchor verifies results (float64 anchor for the big GEMM records)."},
    {"id": "loaded-state-verification",
     "fact": "A placement/speed claim rests on the server's own buffer lines and memory "
             "readings sampled DURING the run, never on launch flags alone."},
    {"id": "same-session-comparisons",
     "fact": "Performance claims rest on same-session comparisons only; clocks and thermals "
             "drift between sessions (a 157 TF control re-measured ~131 TF the same evening)."},
    {"id": "one-job-at-a-time",
     "fact": "Box jobs run one at a time; a submit into a busy agent returns 409. Long jobs "
             "print heartbeats (600 s stall watchdog) and stay under the 7200 s cap."},
    {"id": "side-prefix-only",
     "fact": "From-source libraries install to side prefixes; stock /opt/rocm is never modified."},
    {"id": "orphan-trap",
     "fact": "Cancelling a job does not kill its grandchildren; cleanup pkills by name and "
             "verifies baseline VRAM before the next run."},
]


def recall():
    """Everything the tool knows, in one place."""
    return {"build_signatures": RULES, "runtime_gotchas": RUNTIME_GOTCHAS,
            "donor_patterns": DONOR_PATTERNS, "probe_rules": PROBE_RULES}


def diagnose(log_text):
    """Match a build/configure log against the playbook.
    Returns a list of matched fixes (possibly empty). Empty means the
    tool stops and reports the log verbatim - unknown walls are data,
    not invitations to improvise."""
    hits = []
    for rule in RULES:
        m = re.search(rule["pattern"], log_text, re.IGNORECASE)
        if m:
            hits.append({"rule": rule["id"], "match": m.group(0)[:120],
                         "learned": rule["learned"], "fix": rule["fix"]})
    return hits
