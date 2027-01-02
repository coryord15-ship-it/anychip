import subprocess, os
def run(cmd, timeout=600):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return (r.stdout + r.stderr).strip()
out=[]
print("HB start", flush=True)
out.append("=== rocblas configure: Tensile command ===")
out.append(run("grep -m6 'Tensile_CREATE_COMMAND\\|Tensile_ARCHITECTURE\\|Tensile_LOGIC' ~/r1-configure3.log | cut -c1-900"))
out.append("=== build2 Tensile dir ===")
out.append(run("find ~/rocblas-gfx1010-build2/Tensile -maxdepth 2 | head -n 30; head -n 15 ~/rocblas-gfx1010-build2/Tensile/library/gfx1010/TensileManifest.txt"))
print("HB mid", flush=True)
out.append("=== rocblas cmake Logic dir choice ===")
out.append(run("grep -rn 'Logic' ~/src/rocm-libraries/projects/rocblas/library/CMakeLists.txt ~/src/rocm-libraries/projects/rocblas/cmake/*.cmake 2>/dev/null | grep -i 'asm_\\|logic_path\\|Tensile_LOGIC\\|set(' | head -n 15 | cut -c1-300"))
out.append("=== hipblaslt Make TensileLogic rule ===")
out.append(run("grep -rln 'TensileLogic' ~/hipblaslt-1010-build --include='build.make' --include='*.cmake' 2>/dev/null | head -n 5; grep -rh 'TensileLogic' ~/hipblaslt-1010-build/library/src/amd_detail/rocblaslt/src/CMakeFiles/*/build.make 2>/dev/null | head -n 3 | cut -c1-900"))
txt="\n".join(out)
open(os.path.expanduser('~/stage1-survey/rocblas_cmd.txt'),'w').write(txt)
print(txt[:7000])
print("DONE_STAGE1_JOB7", flush=True)
