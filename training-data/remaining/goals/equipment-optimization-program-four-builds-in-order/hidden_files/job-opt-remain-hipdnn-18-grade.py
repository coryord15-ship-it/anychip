import subprocess, os
os.nice(10)
HARNESS = r'''
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <unordered_map>
#include <vector>
#include <hip/hip_runtime.h>
#include <hipdnn_data_sdk/utilities/Tensor.hpp>
#include <hipdnn_frontend.hpp>
#include <hipdnn_frontend/Utilities.hpp>
using namespace hipdnn_frontend;
int main(int argc, char** argv) {
    const char* expect = argv[1];
    hipDeviceProp_t p;
    if (hipGetDeviceProperties(&p, 0) != hipSuccess) { printf("PROPS_FAIL\n"); return 2; }
    printf("DEVICE name=%s arch=%s\n", p.name, p.gcnArchName);
    if (!strstr(p.name, expect)) { printf("NAME_ASSERT_FAIL expected %s\n", expect); return 3; }
    std::vector<std::string> pluginPaths = {"~/hipdnn-plugin-build/bin"};
    auto perr = setEnginePluginPaths(pluginPaths, PluginLoadingMode::MODE_ABSOLUTE);
    if (perr.is_bad()) { printf("SET_PLUGIN_PATHS_FAIL %s\n", perr.err_msg.c_str()); return 4; }
    auto [handle, handleErr] = hipdnn_frontend::createHipdnnHandle();
    if (handleErr.is_bad()) { printf("HANDLE_FAIL\n"); return 5; }
    const int64_t N=1,C=1,H=6,W=6,K=1,R=3,S=3;
    const int64_t outH=H-R+1, outW=W-S+1;
    auto graph = std::make_shared<hipdnn_frontend::graph::Graph>();
    graph->set_name("Grade_ConvFwd").set_io_data_type(DataType::FLOAT)
          .set_intermediate_data_type(DataType::FLOAT).set_compute_data_type(DataType::FLOAT);
    auto xAttr = std::make_shared<hipdnn_frontend::graph::TensorAttributes>(
        hipdnn_frontend::graph::makeTensorAttributes("X", DataType::FLOAT, {N,C,H,W},
            hipdnn_data_sdk::utilities::generateStrides({N,C,H,W})));
    auto wAttr = std::make_shared<hipdnn_frontend::graph::TensorAttributes>(
        hipdnn_frontend::graph::makeTensorAttributes("W", DataType::FLOAT, {K,C,R,S},
            hipdnn_data_sdk::utilities::generateStrides({K,C,R,S})));
    hipdnn_frontend::graph::ConvFpropAttributes convAttrs;
    convAttrs.set_padding({0,0}).set_stride({1,1}).set_dilation({1,1});
    auto yOut = graph->conv_fprop(xAttr, wAttr, convAttrs);
    yOut->set_data_type(DataType::FLOAT).set_output(true);
    graph->set_preferred_engine_id_ext("EXAMPLE_PROVIDER_CONV_FWD_ENGINE");
    auto result = graph->build(*handle);
    if (result.code != ErrorCode::OK) { printf("BUILD_FAIL %s\n", result.err_msg.c_str()); return 6; }
    std::vector<float> xd(H*W), wd(R*S);
    for (int i=0;i<H*W;i++) xd[i] = ((i*37)%13 - 6) * 0.25f + 0.125f*((i%3)-1);
    for (int j=0;j<R*S;j++) wd[j] = ((j*29)%7 - 3) * 0.2f;
    hipdnn_data_sdk::utilities::Tensor<float> xT({N,C,H,W}); xT.fillWithData(xd.data(), xd.size()*sizeof(float));
    hipdnn_data_sdk::utilities::Tensor<float> wT({K,C,R,S}); wT.fillWithData(wd.data(), wd.size()*sizeof(float));
    hipdnn_data_sdk::utilities::Tensor<float> yT({N,K,outH,outW}); yT.fillWithValue(0.0f);
    std::unordered_map<int64_t, void*> vp;
    vp[xAttr->get_uid()] = xT.memory().deviceData();
    vp[wAttr->get_uid()] = wT.memory().deviceData();
    vp[yOut->get_uid()] = yT.memory().deviceData();
    result = graph->execute(*handle, vp, nullptr);
    if (result.code != ErrorCode::OK) { printf("EXEC_FAIL %s\n", result.err_msg.c_str()); return 7; }
    yT.memory().markDeviceModified();
    auto* y = yT.memory().hostData();
    double maxRel = 0.0; double maxAbs = 0.0;
    for (int64_t oy=0; oy<outH; oy++) for (int64_t ox=0; ox<outW; ox++) {
        double ref = 0.0;
        for (int64_t r2=0;r2<R;r2++) for (int64_t s2=0;s2<S;s2++)
            ref += (double)xd[(oy+r2)*W+(ox+s2)] * (double)wd[r2*S+s2];
        double got = (double)y[oy*outW+ox];
        double ae = std::abs(got-ref);
        double re = ae / std::max(1e-9, std::abs(ref));
        if (re > maxRel) maxRel = re;
        if (ae > maxAbs) maxAbs = ae;
    }
    printf("CONV 1x1x6x6 * 3x3 -> 4x4  MAX_ABS_ERR=%.6e MAX_REL_ERR=%.6e\n", maxAbs, maxRel);
    printf(maxRel < 1e-4 ? "GRADE_PASS\n" : "GRADE_FAIL\n");
    return maxRel < 1e-4 ? 0 : 8;
}
'''
def run(cmd, timeout=900, env=None):
    e = dict(os.environ); e.update(env or {})
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, env=e)
    return (r.stdout + r.stderr).strip(), r.returncode
os.makedirs(os.path.expanduser("~/hipdnn-grade"), exist_ok=True)
open(os.path.expanduser("~/hipdnn-grade/grade.cpp"), "w").write(HARNESS)
INST = "~/hipdnn-gfx1201-1010-install"
cmd1 = (f"/opt/rocm/bin/hipcc -std=c++17 -O2 --offload-arch=gfx1201 --offload-arch=gfx1010 "
        f"-I{INST}/include ~/hipdnn-grade/grade.cpp -o ~/hipdnn-grade/grade "
        f"-L{INST}/lib -lhipdnn_backend -Wl,-rpath,{INST}/lib 2>&1; echo COMPILE_RC=$?")
out, _ = run(cmd1)
print(out[-1500:])
if "COMPILE_RC=0" not in out:
    cmd2 = (f"/opt/rocm/bin/hipcc -std=c++17 -O2 --offload-arch=gfx1201 --offload-arch=gfx1010 "
            f"-I{INST}/include -I~/hipdnn-build/_deps/spdlog-src/include ~/hipdnn-grade/grade.cpp -o ~/hipdnn-grade/grade "
            f"-L{INST}/lib -lhipdnn_backend ~/hipdnn-build/_deps/spdlog-build/libspdlog.a -Wl,-rpath,{INST}/lib 2>&1; echo COMPILE2_RC=$?")
    out, _ = run(cmd2)
    print("FALLBACK:", out[-1500:])
for vis, expect, label in [("0", "9070", "gfx1201"), ("1", "5700", "gfx1010")]:
    if vis == "1":
        out2, _ = run("sudo -n sh -c 'echo on > /sys/bus/pci/devices/0000:07:00.0/power/control; echo on > /sys/bus/pci/devices/0000:07:00.1/power/control'; cat /sys/bus/pci/devices/0000:07:00.0/power/control")
        print("POWER_CONTROL_5700", out2)
    env = {"HIP_VISIBLE_DEVICES": vis, "TENSILE_AUTO_GSU_ALGO": "1"}
    out, rc = run(f"~/hipdnn-grade/grade {expect}; echo GRADE_RC=$?", env=env)
    print(f"--- GRADE {label} ---"); print(out)
    out, rc = run("~/hipdnn-plugin-build/bin/hipdnn_example_provider_sample ~/hipdnn-plugin-build/bin; echo SAMPLE_RC=$?", env=env)
    print(f"--- VENDOR SAMPLE {label} (tail) ---"); print(out[-1800:])
print("[done] hipdnn-grade")
import time; print("HOLD", flush=True); time.sleep(20)
