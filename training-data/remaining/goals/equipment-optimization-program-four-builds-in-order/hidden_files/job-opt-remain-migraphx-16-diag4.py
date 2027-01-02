import subprocess, time
def run(c,timeout=300):
    r=subprocess.run(c,shell=True,capture_output=True,text=True,timeout=timeout); return (r.stdout+r.stderr).strip()
print(run("ls ~/migraphx-gfx1010-install/include/migraphx/ | head -40; echo ---LIBS---; ls ~/migraphx-gfx1010-install/lib/ ~/migraphx-gfx1010-install/lib/migraphx/lib/ 2>/dev/null | head -30; echo ---LDD---; LD_LIBRARY_PATH=~/migraphx-gfx1010-install/lib/migraphx/lib:~/migraphx-deps/install/lib ldd ~/migraphx-gfx1010-install/lib/migraphx/lib/libmigraphx_onnx.so | grep -iE 'protobuf|absl|not found'; echo ---DRIVERLDD---; ldd ~/migraphx-gfx1010-install/bin/migraphx-driver | grep -iE 'protobuf|not found'"))
print("[done] diag4")
print("HOLD",flush=True); time.sleep(15)
