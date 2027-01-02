import subprocess, os, glob
for pat in ['[l]lama-server','[g]gml-rpc-server','[l]lama-bench','[l]lama-cli']:
    subprocess.run(['pkill','-f',pat], capture_output=True)
os.makedirs(os.path.expanduser('~/stage2-seed'), exist_ok=True)
def run(cmd, timeout=600):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return (r.stdout + r.stderr)
out=[]
def add(title, txt):
    out.append(f"===== {title} =====")
    out.append(txt)
    print("HB", title, flush=True)

WT=os.path.expanduser("~/src/rocm-libraries-1010lt/projects/hipblaslt")
add("codegen python command func", run(f"sed -n '1,80p' {WT}/tensilelite/cmake/hipblaslt_codegen.cmake"))
add("grep python_command in build tree", run("grep -rn 'tensilelite' ~/hipblaslt-1010-build --include='build.make' --include='*.cmake' --include='link.txt' -l 2>/dev/null | head -n 20"))
add("build.make logic lines", run("grep -rn -A3 -B3 'tensilelite.*logic' ~/hipblaslt-1010-build --include='build.make' 2>/dev/null | head -n 120"))
add("cache python", run("grep -i 'Python3_EXECUTABLE\\|CMAKE_CXX_COMPILER:\\|CMAKE_INSTALL_PREFIX\\|GPU_TARGETS\\|EXTOPS' ~/hipblaslt-1010-build/CMakeCache.txt | head -n 30"))
add("rocisa built location", run("find ~/hipblaslt-1010-build -name 'rocisa*' -o -name '*rocisa*' 2>/dev/null | head -n 30; ls ~/hipblaslt-1010-build"))
txt="\n".join(out)
open(os.path.expanduser('~/stage2-seed/joba_extract.txt'),'w').write(txt)
print(txt[:7500])
print("DONE_STAGE2_JOBA", flush=True)
