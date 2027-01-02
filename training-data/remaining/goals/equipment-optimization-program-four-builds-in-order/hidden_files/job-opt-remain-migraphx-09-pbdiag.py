import subprocess, time
def run(c,timeout=300):
    r=subprocess.run(c,shell=True,capture_output=True,text=True,timeout=timeout); return (r.stdout+r.stderr).strip()
print(run("ls ~/migraphx-deps/install/include/google/protobuf/text_format.h 2>&1; grep -E 'protobuf_DIR|Protobuf_INCLUDE|PROTOBUF' ~/migraphx-build/CMakeCache.txt | head; grep -B2 -A8 'text_format' ~/migraphx-build/src/onnx/CMakeFiles/migraphx_onnx.dir/*.ninja 2>/dev/null | head -5; grep -rn 'migraphx_onnx' ~/migraphx-build/build.ninja | head -3; grep -A6 'build src/onnx/CMakeFiles/migraphx_onnx.dir/checks.cpp.o' ~/migraphx-build/build.ninja | head -12; grep -c 'error:' ~/migraphx-build.log; grep 'error:' ~/migraphx-build.log | sort -u | head"))
print("[done] pbdiag")
print("HOLD",flush=True); time.sleep(15)
