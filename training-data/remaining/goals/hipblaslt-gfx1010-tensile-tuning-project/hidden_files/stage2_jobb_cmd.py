import subprocess, os
for pat in ['[l]lama-server','[g]gml-rpc-server','[l]lama-bench','[l]lama-cli']:
    subprocess.run(['pkill','-f',pat], capture_output=True)
def run(cmd, timeout=600):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return (r.stdout + r.stderr)
out=[]
def add(t, txt):
    out.append(f"===== {t} ====="); out.append(txt); print("HB", t, flush=True)
add("files with -m tensilelite", run("grep -rln -- '-m tensilelite' ~/hipblaslt-1010-build 2>/dev/null | head -n 30"))
add("grep tensilelite logic lines all", run("grep -rn 'tensilelite' ~/hipblaslt-1010-build --include='build.make' 2>/dev/null | grep -i 'logic\\|create-library' | head -n 40 | cut -c1-2000"))
add("codegen call sites", run("grep -rn 'hipblaslt_make_python_command\\|PYTHONPATH_DIRS\\|create_device_library\\|_cdl_' ~/src/rocm-libraries-1010lt/projects/hipblaslt/tensilelite/cmake/hipblaslt_codegen.cmake | head -n 80"))
add("codegen 230-330", run("sed -n '230,340p' ~/src/rocm-libraries-1010lt/projects/hipblaslt/tensilelite/cmake/hipblaslt_codegen.cmake"))
add("library CMakeLists codegen refs", run("grep -rn 'codegen\\|create_device_library\\|hipblaslt_make_python' ~/src/rocm-libraries-1010lt/projects/hipblaslt/library --include='*.cmake' --include='CMakeLists.txt' | head -n 60"))
txt="\n".join(out)
open(os.path.expanduser('~/stage2-seed/jobb_cmd.txt'),'w').write(txt)
print(txt[:7500])
print("DONE_STAGE2_JOBB", flush=True)
