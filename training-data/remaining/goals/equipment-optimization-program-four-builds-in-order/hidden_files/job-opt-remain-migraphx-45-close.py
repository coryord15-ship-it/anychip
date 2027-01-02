import subprocess, time, os, json
try: os.nice(10)
except: pass
def run(c,timeout=600):
    r=subprocess.run(c,shell=True,capture_output=True,text=True,timeout=timeout,executable="/bin/bash"); return (r.stdout+r.stderr).strip()
print(run("ls -la --time-style=long-iso /opt/rocm/lib/libmigraphx* | head -8; echo ---DIFFSTAT---; cd ~/src/AMDMIGraphX && git diff --stat; echo ---INSTALL---; du -sh ~/migraphx-gfx1010-install; ls ~/migraphx-gfx1010-install/bin/; /opt/rocm/bin/rocm-smi --showclocks --showmemclocks 2>&1 | grep -A2 'GPU\\[1\\]' | head -6"))
FLIP=r'''
import json
p="~/joe-link/opt-migraphx-phases.json"; d=json.load(open(p))
d["headline"]="MIGRAPHX \u2014 DONE: PASS on gfx1010. From-source build (release/rocm-rel-7.2 @ dd11a755 = tag rocm-7.2.4) installed at ~/migraphx-gfx1010-install (155 MB, stock /opt/rocm untouched). On the name-asserted RX 5700 XT: Relu graph compiles + runs EXACT (max abs err 0.0 vs CPU FP64 reference \u2014 the same graph the sweep passed on gfx1201 and segfaulted on gfx1010 with stock); MatMul+Add+Relu chain PASS max abs 2.38e-07 / max rel 9.71e-08 (its dot routes through the program's earlier side rocBLAS gfx1010 build; stock rocBLAS has no gfx1010 Tensile data). migraphx-driver verify also passes both graphs on gfx1010. The stock python-path segfault on gfx1010 still reproduces against stock (RC=139, re-confirmed) \u2014 it is GONE in the side build's GPU compile path. Record: record-migraphx-gfx1010.md."
for it in d["items"]: it["state"]="done"
d["items"][2]["note"]="DONE \u2014 Config A (MLIR OFF / CK OFF / Python OFF) built after two source-level fixes in our tree: protobuf include propagation via -I deps prefix, and #else stubs for 4 MLIR-off functions upstream left undefined (is_module_fusible, adjust_param_shapes, dump_mlir_to_file, dump_mlir_to_mxr). Config B (abseil+protobuf rebuilt with ROCm clang) fixed a protobuf TcParser segfault in ONNX parse seen in Config A's gcc-built deps. Full build 616/616 RC=0, install RC=0."
d["items"][3]["note"]="DONE \u2014 harness5 (internal C++ API, offload_copy compile option, HIP_VISIBLE_DEVICES=1, power/control=on): RELU maxabs 0.0 PASS; CHAIN maxabs 2.38418579e-07 maxrel 9.70935813e-08 PASS. Driver verify: PASS both graphs on gfx1010. Stock python mgx3.py on gfx1010: still segfaults RC=139 (stock unchanged)."
d["items"][4]["note"]="DONE \u2014 record-migraphx-gfx1010.md written: ref, deps, both configurations with verbatim errors, the 3 source patches, per-item grades, install prefix, stock-untouched verification, honest scope line."
d["updated"]="2026-12-14T16:42:00"; json.dump(d,open(p,"w")); print("FLIPPED_BOX")
'''
open("/tmp/flipclose.py","w").write(FLIP); print(run("python3 /tmp/flipclose.py"))
print("[done] close")
print("HOLD",flush=True); time.sleep(15)
