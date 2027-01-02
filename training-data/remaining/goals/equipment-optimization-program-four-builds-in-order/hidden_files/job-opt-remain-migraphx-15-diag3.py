import subprocess, time
def run(c,timeout=300):
    r=subprocess.run(c,shell=True,capture_output=True,text=True,timeout=timeout); return (r.stdout+r.stderr).strip()
print(run("find ~/migraphx-gfx1010-install/include -maxdepth 2 | head -15; echo ---LDD---; LD_LIBRARY_PATH=~/migraphx-gfx1010-install/lib:~/migraphx-deps/install/lib ldd ~/migraphx-gfx1010-install/lib/libmigraphx_onnx.so 2>/dev/null | grep -iE 'protobuf|absl|not found'; echo ---ALLLDD---; LD_LIBRARY_PATH=~/migraphx-gfx1010-install/lib:~/migraphx-deps/install/lib ldd ~/migraphx-gfx1010-install/lib/libmigraphx_onnx.so 2>/dev/null | head -20; echo ---PBVER---; grep -r 'GOOGLE_PROTOBUF_VERSION ' ~/migraphx-deps/install/include/google/protobuf/port_def.inc | head -2; strings ~/migraphx-gfx1010-install/lib/libmigraphx_onnx.so | grep -iE 'protobuf.*3\\.|libprotobuf' | head -5"))
print("[done] diag3")
print("HOLD",flush=True); time.sleep(15)
