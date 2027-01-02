
import json
P="~/joe-link/opt-hipdnn-phases.json"
d=json.load(open(P))
upd={0: ('done', 'DONE — source = ~/src/rocm-libraries/projects/hipdnn @ a834f960 (tree pristine). Builds backend lib + frontend + data/flatbuffers/test/plugin SDKs + tests + tools; NO GPU_TARGETS/AMDGPU_TARGETS anywhere in the project — hipDNN itself is host C++; GPU execution is delegated to engine plugins (no official plugin in-tree; samples/example_engine_plugin ships naive HIP ConvForward + Relu kernels). Deps: spdlog 1.15.3 / flatbuffers / nlohmann_json 3.12.0 / gtest via FetchContent (none installed system-wide; box has internet, github 200). MIOpen referenced only by samples/tools, not the core build. In-tree grading assets: samples/convolution, samples/batchnorm, example_engine_plugin tests (TestConvFwdPlan etc.).'), 1: ('running', 'Configure running (job opt-remain-hipdnn-05-configure): out-of-tree ~/hipdnn-build, Release, tests skipped for the core build, prefix ~/hipdnn-gfx1201-1010-install.')}
for idx,(st,note) in upd.items():
    d["items"][int(idx)]["state"]=st
    if note is not None: d["items"][int(idx)]["note"]=note
d["updated"]='2026-12-14T14:24:00'
open(P,"w").write(json.dumps(d,ensure_ascii=False)+"\n")
print("FLIPPED", [(d["items"][int(i)]["name"][:40], d["items"][int(i)]["state"]) for i in upd])
print("[done] flip")
import time; time.sleep(15)
