import subprocess, os
def run(cmd, timeout=600):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return (r.stdout + r.stderr).strip()
out=[]
print("HB start", flush=True)
out.append("=== hipblaslt_codegen.cmake 300-430 ===")
out.append(run("sed -n '300,430p' ~/src/rocm-libraries-1010lt/projects/hipblaslt/tensilelite/cmake/hipblaslt_codegen.cmake"))
txt="\n".join(out)
open(os.path.expanduser('~/stage1-survey/codegen.txt'),'w').write(txt)
print(txt[:7000])
print("DONE_STAGE1_JOB11", flush=True)
