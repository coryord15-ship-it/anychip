import subprocess, sys

def run(cmd):
    print("### " + cmd, flush=True)
    p = subprocess.run(cmd, shell=True, executable="/bin/bash",
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    out = p.stdout
    print(out[-3500:] if len(out) > 3500 else out, flush=True)
    print("### rc=%d" % p.returncode, flush=True)

print("HEARTBEAT start", flush=True)
for pat in ["[l]lama-server", "[g]gml-rpc-server", "[l]lama-bench", "[l]lama-cli"]:
    subprocess.run("pkill -f '%s'" % pat, shell=True, executable="/bin/bash")
run("ls -la ~/stage5-fp16-seed/ ~/stage4-fp16-seed/ 2>&1")
run("head -n 30 ~/stage5_emit.log 2>&1")
run("ls -d ~/stage* 2>/dev/null; ls ~/stage4/ 2>/dev/null | head -30")
run("find ~/src/rocm-libraries-1010lt/projects/hipblaslt -type d -name gfx1010 2>/dev/null; find ~/src/rocm-libraries-1010lt/projects/hipblaslt -path '*asm_full/gfx1010*' -type f 2>/dev/null")
run("grep -E 'Python3_EXECUTABLE|CMAKE_PREFIX_PATH|CMAKE_INSTALL_PREFIX|GPU_TARGETS|CMAKE_CXX_COMPILER:' ~/hipblaslt-1010-build/CMakeCache.txt 2>/dev/null | head; ls ~/hipblaslt-1010-build | head -30")
run("grep -rn 'GlobalSplitU' ~/stage5-fp16-seed/ | head; echo ---; ls ~/stage3-fp16/ 2>/dev/null")
print("HEARTBEAT done", flush=True)
