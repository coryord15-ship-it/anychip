import subprocess
def sh(cmd):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    return (r.stdout + r.stderr).strip()
print(sh("ls -la ~/fp8-2000-run-zb/c1_vulkan/ 2>/dev/null"))
print(sh("grep -rl 'ooperative' ~/fp8-2000-run-zb/ 2>/dev/null | head"))
print(sh("ls ~/battery-out/s5/ 2>/dev/null"))
