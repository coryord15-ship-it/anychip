import subprocess, os, hashlib
os.nice(10)
os.environ["CMAKE_BUILD_PARALLEL_LEVEL"] = "8"
def run(cmd, timeout=2400):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return (r.stdout + r.stderr), r.returncode
# stock snapshot
out, _ = run("find /opt/rocm/include /opt/rocm/lib -type f | sort | xargs sha256sum 2>/dev/null | sha256sum; ls /opt/rocm/lib/libhipdnn* 2>&1 | head -2")
print("STOCK_ROCM_TREE_HASH_BEFORE", out.strip()[:300])
cmd = ("rm -rf ~/hipdnn-build && cmake -S ~/src/rocm-libraries/projects/hipdnn -B ~/hipdnn-build "
       "-DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=~/hipdnn-gfx1201-1010-install "
       "-DHIPDNN_SKIP_TESTS=ON -DENABLE_CLANG_TIDY=OFF -DENABLE_CLANG_FORMAT=OFF -DALLOW_FETCH_DEPS=ON -DHIPDNN_ENABLE_CUDNN_COMPATIBILITY=OFF "
       "> ~/hipdnn-configure.log 2>&1; echo CFG_RC=$?")
out, rc = run(cmd)
print(out.strip()[-500:])
out, _ = run("tail -40 ~/hipdnn-configure.log")
print("=== configure log tail ===")
print(out)
print("[done] hipdnn-configure")
import time; print("HOLD", flush=True); time.sleep(20)
