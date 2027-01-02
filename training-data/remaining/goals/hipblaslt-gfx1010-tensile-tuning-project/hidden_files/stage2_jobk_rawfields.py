import subprocess, os
for pat in ['[l]lama-server','[g]gml-rpc-server','[l]lama-bench','[l]lama-cli']:
    subprocess.run(['pkill','-f',pat], capture_output=True)
def run(cmd, timeout=600):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return (r.stdout + r.stderr)
print(run("grep -n 'ISA:\\|MatrixInstruction:\\|EnableMatrixInstruction:' ~/stage2-seed/template_gfx1103.yaml | head -n 30"))
print(run("grep -n -A4 '^  ISA:' ~/stage2-seed/template_gfx1103.yaml | head -n 30"))
print(run("grep -n -A6 'MatrixInstruction:' ~/stage2-seed/template_gfx1103.yaml | head -n 40"))
print("DONE_STAGE2_JOBK", flush=True)
