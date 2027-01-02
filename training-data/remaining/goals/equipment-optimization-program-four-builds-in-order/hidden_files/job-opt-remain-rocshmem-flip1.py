
import json
P="~/joe-link/opt-rocshmem-phases.json"
d=json.load(open(P))
upd={0: ('done', ' DONE — ref release/rocm-rel-7.2 @ 61f20f34 (the ROCm 7.2 release branch; tree carries the upstream gfx1201 fix #399, version 3.2.0). Backends: IPC (single-node), RO (multi-node + IPC intra-node), GDA per-vendor NIC (mlx5/bnxt/ionic — none on this box). Canonical configs: ipc_single (USE_IPC=ON, USE_SINGLE_NODE=ON) fits this box; ro_ipc is Config B. CMake DEFAULT_GPUS includes gfx1201 but NOT gfx1010 — GPU_TARGETS=gfx1201;gfx1010 passed explicitly. Deps: ROCm-aware UCX >=1.17 + Open MPI >=5.0.6 built from source (apt 4.1.6/1.16 are neither ROCm-aware nor new enough) into ~/rocshmem-deps, detached build launched.'), 1: ('running', 'Deps build launched detached (UCX v1.17.x --with-rocm, then Open MPI v5.0.x --with-ucx). Config A = ipc_single; Config B = ro_ipc if A blocks.')}
for idx,(st,note) in upd.items():
    d["items"][int(idx)]["state"]=st
    if note is not None: d["items"][int(idx)]["note"]=note
d["updated"]='2026-12-14T15:00:00'
open(P,"w").write(json.dumps(d,ensure_ascii=False)+"\n")
print("FLIPPED", [(d["items"][int(i)]["name"][:40], d["items"][int(i)]["state"]) for i in upd])
print("[done] flip")
import time; time.sleep(15)
