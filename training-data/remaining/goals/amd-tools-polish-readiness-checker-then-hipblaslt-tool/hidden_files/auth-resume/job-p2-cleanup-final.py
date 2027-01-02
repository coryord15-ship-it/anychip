import os, shutil, subprocess
os.nice(10)
removed=[]
def rm(p):
    if os.path.exists(p):
        s=os.path.getsize(p) if os.path.isfile(p) else int(subprocess.run(f"du -sb {p} | cut -f1", shell=True, capture_output=True, text=True).stdout.strip() or 0)
        if os.path.isfile(p): os.remove(p)
        else: shutil.rmtree(p)
        removed.append((p,s)); print(f"removed {p} {s/1e9:.2f} GB")
P2="/mnt/nvme-stage/auth-work/phase2"
for f in ["qwen4-f16.gguf","qwen4-q8_0-baseline.gguf","qwen4-q8_0-splitmix.gguf"]:
    rm(f"{P2}/{f}")
# any remaining candidate Q8/DMG heavies in phase2 root
for f in os.listdir(P2):
    fp=f"{P2}/{f}"
    if os.path.isfile(fp) and os.path.getsize(fp)>1e9:
        rm(fp)
# damaged intermediates (Phase 1 sets)
rm("/mnt/nvme-stage/auth-work/damaged")
total=sum(s for _,s in removed)
print(f"TOTAL RECLAIMED {total/1e9:.2f} GB across {len(removed)} items")
print(subprocess.run("df -h /mnt/nvme-stage | tail -1", shell=True, capture_output=True, text=True).stdout)
print("kept: auth-models (bed models), phase2/results, phase2/slices, rocblas-merged, all workspace records/scripts")
print("=== done ===")
