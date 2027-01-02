import subprocess, os, threading, time
os.nice(10)
def run(cmd, timeout=1200):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return (r.stdout + r.stderr).strip(), r.returncode
out, _ = run("sed -n '1,80p' ~/src/rocm-libraries/projects/hipdnn/samples/example_engine_plugin/kernels/CMakeLists.txt; echo ===SRC===; sed -n '1,60p' ~/src/rocm-libraries/projects/hipdnn/samples/example_engine_plugin/CMakeLists.txt")
print(out[:3500])
out, rc = run("rm -rf ~/hipdnn-plugin-build && cmake -S ~/src/rocm-libraries/projects/hipdnn/samples/example_engine_plugin -B ~/hipdnn-plugin-build -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH='~/hipdnn-gfx1201-1010-install;/opt/rocm' -DALLOW_FETCH_DEPS=ON -DENABLE_CLANG_TIDY=OFF -DENABLE_CLANG_FORMAT=OFF -DCMAKE_HIP_ARCHITECTURES='gfx1201;gfx1010' > ~/hipdnn-plugin-configure.log 2>&1; echo PCFG_RC=$?")
print(out[-400:])
out, _ = run("tail -20 ~/hipdnn-plugin-configure.log")
print(out)
print("[done] plugin-configure")
print("HOLD", flush=True); time.sleep(20)
