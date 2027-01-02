import os
for cand in ["B8-X1","B8-X2","blk_f8_e4m3_b32","f16_e4m11"]:
    p=f"/mnt/nvme-stage/auth-work/phase2/qwen4-q8_0-{cand}.DONE"
    if os.path.exists(p):
        os.remove(p); print("removed DONE", cand)
print("=== done ===")
