import subprocess, time
def run(c,timeout=120):
    r=subprocess.run(c,shell=True,capture_output=True,text=True,timeout=timeout); return (r.stdout+r.stderr).strip()
print(run("grep -E '_RC=|DEPS_ALL_DONE|Error|error:' ~/migraphx-deps.log | tail -15; echo ---TAIL---; tail -3 ~/migraphx-deps.log; ls ~/migraphx-deps/install/lib/cmake/ 2>/dev/null; pgrep -fc migraphx-deps-build || echo NO_DEPS_PROC"))
print("[done] depsstat")
print("HOLD",flush=True); time.sleep(15)
