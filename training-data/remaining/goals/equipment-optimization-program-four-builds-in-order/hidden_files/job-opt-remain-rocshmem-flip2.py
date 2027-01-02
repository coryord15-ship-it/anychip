
import json
P="~/joe-link/opt-rocshmem-phases.json"
d=json.load(open(P))
upd={1: ('done', ' DONE — Config A (ipc_single flags: USE_IPC=ON, USE_SINGLE_NODE=ON, GDA/RO OFF) configured RC=0 with GPU_TARGETS=gfx1201;gfx1010 against ROCm-aware deps built from source: UCX 1.17.0 (--with-rocm, libuct_rocm present) + Open MPI 5.0.12rc1 (--with-ucx) in ~/rocshmem-deps. Apt additions for dep builds: libtool, flex, bison, libnuma-dev (+libfl-dev). Config B (ro_ipc) held in reserve — A did not block.'), 2: ('done', ' DONE — build RC=0 + install RC=0 in one slice (~1 min): librocshmem.a (4,273,500 B) + headers + rocshmem_info in ~/rocshmem-gfx1201-1010-install; functional + unit test binaries also built.'), 3: ('running', 'Writing the grade harness from the in-tree examples/API (init/teardown per card + cross-device put/get).')}
for idx,(st,note) in upd.items():
    d["items"][int(idx)]["state"]=st
    if note is not None: d["items"][int(idx)]["note"]=note
d["updated"]='2026-12-14T15:11:00'
open(P,"w").write(json.dumps(d,ensure_ascii=False)+"\n")
print("FLIPPED", [(d["items"][int(i)]["name"][:40], d["items"][int(i)]["state"]) for i in upd])
print("[done] flip")
import time; time.sleep(15)
