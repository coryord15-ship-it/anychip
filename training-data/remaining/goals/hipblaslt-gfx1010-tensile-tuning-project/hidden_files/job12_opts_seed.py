import subprocess, os
def run(cmd, timeout=600):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return (r.stdout + r.stderr).strip()
out=[]
print("HB start", flush=True)
out.append("=== codegen opts 200-300 ===")
out.append(run("sed -n '200,300p' ~/src/rocm-libraries-1010lt/projects/hipblaslt/tensilelite/cmake/hipblaslt_codegen.cmake | grep -n 'opts\\|arch\\|ARCH' | head -n 40"))
out.append("=== LOGIC_PATH call site ===")
out.append(run("grep -rn 'LOGIC_PATH\\|create_device_library\\|cdl_' ~/src/rocm-libraries-1010lt/projects/hipblaslt/library/CMakeLists.txt ~/src/rocm-libraries-1010lt/projects/hipblaslt/tensilelite/CMakeLists.txt 2>/dev/null | head -n 20 | cut -c1-280"))
print("HB mid", flush=True)
B="~/src/rocm-libraries-1010lt/projects/hipblaslt/library/src/amd_detail/rocblaslt/src/Tensile/Logic/asm_full/gfx1103"
out.append("=== gfx1103 tree + smallest yaml head ===")
out.append(run(f"find {B} -name '*.yaml' | wc -l; F=$(find {B} -name '*.yaml' -printf '%s %p\\n' | sort -n | head -n 1 | cut -d' ' -f2-); echo SMALLEST=$F; wc -c \"$F\"; head -n 50 \"$F\""))
out.append("=== gfx1010 in rocisa / GpuArch ===")
out.append(run("grep -rln 'gfx1010' ~/src/rocm-libraries-1010lt/projects/hipblaslt/tensilelite/rocisa/ 2>/dev/null | head -n 8; grep -n 'gfx101\\|gfx1100\\|class GpuArch\\|ArchName' ~/src/rocm-libraries-1010lt/projects/hipblaslt/tensilelite/tensilelite/GpuArch.py | head -n 20"))
txt="\n".join(out)
open(os.path.expanduser('~/stage1-survey/opts_seed.txt'),'w').write(txt)
print(txt[:7000])
print("DONE_STAGE1_JOB12", flush=True)
