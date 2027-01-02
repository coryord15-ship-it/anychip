import subprocess, os
os.nice(10)
def run(cmd, timeout=120):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return (r.stdout + r.stderr).strip()
print(run("sed -n '1,120p' ~/src/rocm-libraries/projects/hipdnn/samples/example_engine_plugin/sample/ExampleProviderSample.cpp"))
print("[done] convsrc1")
import time; print("HOLD", flush=True); time.sleep(20)
