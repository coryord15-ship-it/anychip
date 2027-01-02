import subprocess, os
for pat in ['[l]lama-server','[g]gml-rpc-server','[l]lama-bench','[l]lama-cli']:
    subprocess.run(['pkill','-f',pat], capture_output=True)
def run(cmd, timeout=1200):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return (r.stdout + r.stderr)
os.makedirs(os.path.expanduser('~/stage9_recon'), exist_ok=True)
LOG = os.path.expanduser('~/stage9_recon/job18.txt')
def emit(s):
    with open(LOG,'a') as fh: fh.write(s + "\n")
    print(s, flush=True)
emit("=== seed check ===")
emit(run("ls ~/stage7-fp16-seed/ ~/stage3-fp16/attempt4/ 2>&1; md5sum ~/stage7-fp16-seed/*.yaml ~/stage3-fp16/attempt4/*.yaml 2>/dev/null"))
emit(run("grep -n 'SourceSwap\\|GlobalSplitU\\|StoreVectorWidth\\|UseSubtileImpl\\|ThreadTile\\|MacroTile\\|WorkGroup:' ~/stage7-fp16-seed/*.yaml | head -40"))
emit("=== patch ComputeStoreVgprs.py ===")
F = os.path.expanduser('~/src/rocm-libraries-1010lt/projects/hipblaslt/tensilelite/tensilelite/Components/ComputeStoreVgprs.py')
run("cp " + F + " ~/stage9_recon/ComputeStoreVgprs.py.orig")
lines = open(F).read().split('\n')
# file lines are 1-indexed in reports; python list is 0-indexed: file line N = lines[N-1]
assert lines[34].startswith('class ComputeStoreVgprsVALU'), lines[34]
assert lines[125].startswith('class ComputeStoreVgprsMFMA'), lines[125]
block = lines[34:125]  # file lines 35..125 (class + trailing blank)
text = '\n'.join(block)
counts = {}
for old, new in [
  ('class ComputeStoreVgprsVALU(ComputeStoreVgprs):', 'class ComputeStoreVgprsVALUSwap(ComputeStoreVgprs):'),
  ('"SourceSwap": False}', '"SourceSwap": True}'),
  ('Module("ComputeStoreVgprsVALU")', 'Module("ComputeStoreVgprsVALUSwap")'),
  ('ComputeStoreVgprsVALU_tmpSgprInfo', 'ComputeStoreVgprsVALUSwap_tmpSgprInfo'),
  ('ComputeStoreVgprsVALU_tmpVgpr', 'ComputeStoreVgprsVALUSwap_tmpVgpr'),
]:
    counts[old] = text.count(old)
    text = text.replace(old, new)
emit("replacement counts: " + str(counts))
assert counts['class ComputeStoreVgprsVALU(ComputeStoreVgprs):'] == 1
assert counts['"SourceSwap": False}'] == 1
assert counts['Module("ComputeStoreVgprsVALU")'] == 1
header = [
  '# --------------------------------------------------------------------------',
  '# ComputeStoreVgprsVALUSwap (Stage 9, gfx1010 tuning project, Dec 12 2026):',
  '# derived component for (EnableMatrixInstruction=False, SourceSwap=True).',
  '# Derivation: in the VALU path the accumulator register<->element map is',
  '# swap-invariant (AsmStoreState VALU branch, LraTileAssignmentVALU,',
  '# NotLocalFullTileElementsVALU, ShiftVectorComponentsVALU and the MAC',
  '# components all ignore SourceSwap; every swap branch in the tree is',
  '# MFMA-gated), so the store coordinates equal the VALU decomposition',
  '# verbatim. Body is ComputeStoreVgprsVALU re-keyed; correctness is gated',
  '# on the Stage 9 on-card addressing proof, not on this comment.',
  '# --------------------------------------------------------------------------',
]
newblock = header + text.split('\n')
out = lines[:125] + newblock + lines[125:]
open(F,'w').write('\n'.join(out))
emit("patched written; new class line: " + [l for l in out if l.startswith('class ComputeStoreVgprsVALUSwap')][0])
emit(run("/usr/bin/python3 -m py_compile " + F + " && echo PY_COMPILE_OK"))
emit(run("cd ~/src/rocm-libraries-1010lt && git diff --stat; git diff -- projects/hipblaslt/tensilelite/tensilelite/Components/ComputeStoreVgprs.py > ~/stage9_recon/stage9_component.diff; wc -l ~/stage9_recon/stage9_component.diff"))
print("DONE_STAGE9_JOB18", flush=True)
