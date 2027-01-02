import subprocess
def run(cmd, timeout=120):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return (r.stdout + r.stderr).strip()
print(run("grep -E 'UCX_DONE|OMPI_DONE|DEPS_BUILD_ALL_DONE|=== .* CLONE ===|Error|error:' ~/rocshmem-deps-build.log | tail -15; echo ---TAIL---; tail -4 ~/rocshmem-deps-build.log; echo ---; ls ~/rocshmem-deps/ucx/lib/libuct* ~/rocshmem-deps/ompi/bin/mpirun 2>&1 | head; pgrep -f rocshmem-deps-build.sh >/dev/null && echo BUILD_RUNNING || echo BUILD_NOT_RUNNING"))
print("[done] depsstat")
import time; time.sleep(15)
