import glob, os, subprocess, sys

print("python:", sys.version)
bench = r"D:\YourProject\moe-arm2\vulkan-official\b12843\llama-bench.exe"
print("bench exists:", os.path.exists(bench))
hits = glob.glob(r"~\.lmstudio\models\**\*UD-Q3_K_XL*.gguf", recursive=True)
print("model hits:", hits)
for h in hits:
    print("size:", h, os.path.getsize(h))

# GPU counters via powershell
ps = (
    "$d = (Get-Counter '\\GPU Adapter Memory(*)\\Dedicated Usage').CounterSamples | "
    "Measure-Object -Property CookedValue -Sum; "
    "$s = (Get-Counter '\\GPU Adapter Memory(*)\\Shared Usage').CounterSamples | "
    "Measure-Object -Property CookedValue -Sum; "
    "Write-Output (\"DED_MB=\" + [math]::Round($d.Sum/1MB,1)); "
    "Write-Output (\"SHR_MB=\" + [math]::Round($s.Sum/1MB,1))"
)
r = subprocess.run(["powershell", "-NoProfile", "-Command", ps],
                   capture_output=True, text=True, timeout=120)
print("gpu counters rc:", r.returncode)
print(r.stdout)
print(r.stderr[-500:] if r.stderr else "")

# free RAM via CIM
ps2 = "$os = Get-CimInstance Win32_OperatingSystem; Write-Output (\"FREE_GB=\" + [math]::Round($os.FreePhysicalMemory/1MB,2))"
r2 = subprocess.run(["powershell", "-NoProfile", "-Command", ps2],
                    capture_output=True, text=True, timeout=120)
print(r2.stdout)

# llama processes?
r3 = subprocess.run(["tasklist", "/FI", "IMAGENAME eq llama-bench.exe"],
                    capture_output=True, text=True, timeout=60)
print(r3.stdout)
r4 = subprocess.run(["tasklist", "/FI", "IMAGENAME eq llama-server.exe"],
                    capture_output=True, text=True, timeout=60)
print(r4.stdout)
print("PROBE DONE")
