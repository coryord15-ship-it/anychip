import subprocess, time, os
try: os.nice(10)
except: pass
def run(c,timeout=600,env=None):
    e=dict(os.environ); e.update(env or {})
    r=subprocess.run(c,shell=True,capture_output=True,text=True,timeout=timeout,env=e); return r.returncode,(r.stdout+r.stderr).strip()
rc,o=run("ls /opt/rocm/bin/migraphx* 2>/dev/null; cd ~/migraphx-grade && timeout 120 /opt/rocm/bin/migraphx-driver read relu.onnx 2>&1 | head -12; echo STOCK_READ_RC=$?",timeout=200)
print("STOCK_DRIVER", o[-1200:])
rc,o=run("grep -nE 'parse_onnx|load_onnx|struct program|compile\\(' ~/migraphx-gfx1010-install/include/migraphx/migraphx.hpp | head -15; ls ~/migraphx-gfx1010-install/include/migraphx/onnx/; grep -nE 'load|parse' ~/migraphx-gfx1010-install/include/migraphx/onnx/*.hpp 2>/dev/null | head -8; grep -nE 'gpu|target' ~/migraphx-gfx1010-install/include/migraphx/migraphx.hpp | head -8")
print("API", o[-1800:])
print("[done] stockcheck")
print("HOLD",flush=True); time.sleep(15)
