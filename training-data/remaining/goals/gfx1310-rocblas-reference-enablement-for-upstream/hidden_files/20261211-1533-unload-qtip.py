import subprocess, os, time
def run(cmd, timeout=120):
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return p.returncode, (p.stdout+p.stderr).strip()
    except Exception as e:
        return -1, f"ERR {e}"
rc, dl = run("ls -d ~/src/llvm-project-staging/amd/device-libs 2>/dev/null; find ~/src/llvm-project-staging -maxdepth 3 -name 'device-libs' -o -maxdepth 3 -name 'oclc*' 2>/dev/null | head -4")
print("DEVLIBS_IN_LLVM_TREE:\n" + (dl if dl else "(not found at top levels)"), flush=True)
for pat in ["llama-server", "ggml-rpc-server"]:
    run(f"pkill -f '[{pat[0]}]{pat[1:]}'")
deadline = time.time() + 90; clean = False
while time.time() < deadline:
    _, v = run("rocm-smi --showmeminfo vram 2>/dev/null | grep -iE 'Used Memory'")
    nums = []
    for line in v.split("\n"):
        try: nums.append(int(line.rsplit(":", 1)[1].strip()) // 1048576)
        except Exception: pass
    _, ps = run("pgrep -a -f '[l]lama|[g]gml-rpc' | head -2")
    if len(nums) >= 3 and nums[0] < 1000 and nums[2] < 300 and not ps:
        clean = True; break
    time.sleep(3)
_, fr = run("free -m | sed -n 2p")
print(("UNLOADED_CLEAN " if clean else "UNLOAD_INCOMPLETE ") + fr.strip()[:70], flush=True)
print("DONE_UNLOAD", flush=True)
