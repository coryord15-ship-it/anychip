import subprocess, os
os.nice(10)
def run(cmd, timeout=300, env=None):
    e = dict(os.environ); e.update(env or {})
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, env=e)
    return (r.stdout + r.stderr).strip(), r.returncode
out, _ = run("grep -n 'main\\|verify\\|Verify\\|PASS\\|FAIL\\|error\\|Error\\|plugin' ~/src/rocm-libraries/projects/hipdnn/samples/example_engine_plugin/sample/ExampleProviderSample.cpp | head -40; wc -l ~/src/rocm-libraries/projects/hipdnn/samples/example_engine_plugin/sample/ExampleProviderSample.cpp")
print(out)
out, _ = run("ls ~/hipdnn-plugin-build/bin/; ~/hipdnn-plugin-build/bin/hipdnn_example_provider_sample --help 2>&1 | head -20; echo HELP_RC=$?")
print(out[:1500])
print("[done] samplecheck")
import time; print("HOLD", flush=True); time.sleep(20)
