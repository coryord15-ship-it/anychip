DRAFT - NOT POSTED

LLVM Znver5 scheduling-model draft generated from AnyChip CPU probes.
Cory's explicit go is required before any upstream post.
Nothing in this directory has been posted.

LLVM main currently maps znver5 to Znver4Model in llvm/lib/Target/X86/X86.td. This draft does not copy Znver4 numbers.

Source status: UNVERIFIED
No live 9900X3D latency table is present. Every write is UNVERIFIED.

Proposed TableGen fragment for llvm/lib/Target/X86/X86ScheduleZnver5.td:

```tablegen
// DRAFT - NOT POSTED
def Znver5Model : SchedMachineModel {
  let CompleteModel = 0; // incomplete until live measurements land
}

// add_r64_r64: latency UNVERIFIED (no live measurement)
// def : WriteRes<WriteALU, []> { let Latency = UNVERIFIED; }
// imul_r64_r64: latency UNVERIFIED (no live measurement)
// def : WriteRes<WriteIMul64, []> { let Latency = UNVERIFIED; }
// xor_r64_r64: latency UNVERIFIED (no live measurement)
// def : WriteRes<WriteALU, []> { let Latency = UNVERIFIED; }
// vfmadd231pd_ymm: latency UNVERIFIED (no live measurement)
// def : WriteRes<WriteFMA, []> { let Latency = UNVERIFIED; }
// vaddpd_ymm: latency UNVERIFIED (no live measurement)
// def : WriteRes<WriteFAdd, []> { let Latency = UNVERIFIED; }
// vfmadd231pd_zmm: latency UNVERIFIED (no live measurement)
// def : WriteRes<WriteFMA, []> { let Latency = UNVERIFIED; }
```

