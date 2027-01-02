import subprocess
def run(cmd, timeout=120):
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return (p.stdout+p.stderr).strip()
    except Exception as e:
        return f"ERR {e}"
print(run("pkill -f 'http.server 8899'; sleep 1; ss -tlnp 2>/dev/null | grep -c 8899 || true")[:100], flush=True)
fix = r'''
p = "~/src/rocm-libraries-1310/projects/rocblas/CMakeLists.txt"
s = open(p).read()
s = s.replace(':xnack+");gfx1310', ':xnack+;gfx1310:xnack+")')
s = s.replace('");gfx1310', ';gfx1310")')
open(p, "w").write(s)
d = "~/src/rocm-libraries-1310/projects/rocblas/GFX1310-ROCBLAS.md"
t = open(d).read()
t = t.replace("including its CU counts and the\n   `Device 73bf` tag", "including its CU counts and its\n   device tags (73bf / 744c)")
open(d, "w").write(t)
print("box worktree fixed; gfx1310 lines:", sum(1 for l in s.split("\n") if "gfx1310" in l), "| broken:", sum(1 for l in s.split("\n") if '");gfx1310' in l))
'''
print(run("python3 << 'PYEOF'\n" + fix + "\nPYEOF")[:300], flush=True)
print(run("cd ~/src/rocm-libraries-1310 && git add -A && git commit -q -m 'Fix TARGET_LIST gfx1310 syntax (inside the quotes) + doc device tags' && git log --oneline -2 | head -2")[:300], flush=True)
print("DONE_BOX_CLEANUP", flush=True)
