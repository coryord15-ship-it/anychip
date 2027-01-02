import subprocess, os
for pat in ['[l]lama-server','[g]gml-rpc-server','[l]lama-bench','[l]lama-cli']:
    subprocess.run(['pkill','-f',pat], capture_output=True)
def run(cmd, timeout=600):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return (r.stdout + r.stderr)
print(run("grep -n 'ScheduleIterAlg' ~/stage2-seed/template_gfx1103.yaml ~/hipblaslt-gfx1010-seed/*.yaml | head"))
print(run("grep -rn 'ScheduleIterAlg' ~/src/rocm-libraries-1010lt/projects/hipblaslt/tensilelite/tensilelite/Common/ValidParameters.py | head -n 10"))
print("DONE_STAGE2_JOBP", flush=True)
