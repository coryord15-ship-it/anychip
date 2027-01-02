import json, os, subprocess

def sh(cmd):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=120)
    return (r.stdout + r.stderr).strip()

print("=== settle_rig.cpp FB1 context ===")
print(sh("grep -n 'FB1' ~/battery-out/settle/settle_rig.cpp | head -30"))
print("=== settle_rig.cpp FB1 struct bodies ===")
print(sh("awk '/struct OpFB1IU4/,/^};/' ~/battery-out/settle/settle_rig.cpp; awk '/struct OpFB1IU8/,/^};/' ~/battery-out/settle/settle_rig.cpp"))
print("=== objdump availability + ds counts on followup binary ===")
print(sh("ls -la /opt/rocm/bin/llvm-objdump /opt/rocm/llvm/bin/llvm-objdump 2>&1 | head -4"))
print(sh("for p in /opt/rocm/bin/llvm-objdump /opt/rocm/llvm/bin/llvm-objdump; do if [ -x $p ]; then echo USING $p; $p -d ~/battery-out/followup/followup_rig 2>/dev/null | grep -c 'ds_read'; $p -d ~/battery-out/followup/followup_rig 2>/dev/null | grep -c 'ds_load'; break; fi; done"))
print("=== followup_rig.json (minified) ===")
p = os.path.expanduser("~/battery-out/followup/followup_rig.json")
d = json.load(open(p))
print(json.dumps(d))
