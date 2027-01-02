
import json
P="~/joe-link/opt-hipdnn-phases.json"
d=json.load(open(P))
upd={1: ('done', 'DONE — configure RC=0 (needs -DENABLE_CLANG_FORMAT=OFF [no clang-format on box] and -DALLOW_FETCH_DEPS=ON [flatbuffers/spdlog/nlohmann_json fetched; verbatim errors for both recorded in the record]); build RC=0 in ONE slice (~1 min, 109 host TUs — hipDNN core is host C++, no GPU targets to split); install RC=0 to ~/hipdnn-gfx1201-1010-install (29 MB, libhipdnn_backend.so + SDK headers/cmake packages). Stock /opt/rocm tree hash identical before/after (bac873ad…); source tree pristine.'), 2: ('running', 'Load probe running — dlopen/link trivial caller per chip, card name-asserted; grade path via in-tree example_engine_plugin (naive HIP ConvForward) under inspection.')}
for idx,(st,note) in upd.items():
    d["items"][int(idx)]["state"]=st
    if note is not None: d["items"][int(idx)]["note"]=note
d["updated"]='2026-12-14T14:38:00'
open(P,"w").write(json.dumps(d,ensure_ascii=False)+"\n")
print("FLIPPED", [(d["items"][int(i)]["name"][:40], d["items"][int(i)]["state"]) for i in upd])
print("[done] flip")
import time; time.sleep(15)
