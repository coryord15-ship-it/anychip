import subprocess, sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
out = subprocess.run(["tasklist"], capture_output=True, text=True, timeout=60).stdout
low = out.lower()
for n in ("llama-bench.exe", "llama-server.exe", "llama-cli.exe",
          "test-backend-ops.exe", "llama-perplexity.exe"):
    print(n, "RUNNING" if n in low else "absent")
ps = ("$d=(Get-Counter '\\GPU Adapter Memory(*)\\Dedicated Usage')"
      ".CounterSamples|Measure-Object -Property CookedValue -Sum;"
      "$s=(Get-Counter '\\GPU Adapter Memory(*)\\Shared Usage')"
      ".CounterSamples|Measure-Object -Property CookedValue -Sum;"
      "Write-Output ('DED_MB=' + [math]::Round($d.Sum/1MB,1));"
      "Write-Output ('SHR_MB=' + [math]::Round($s.Sum/1MB,1));"
      "$o=Get-CimInstance Win32_OperatingSystem;"
      "Write-Output ('FREE_GB=' + [math]::Round($o.FreePhysicalMemory/1MB,2))")
r = subprocess.run(["powershell", "-NoProfile", "-Command", ps],
                   capture_output=True, text=True, timeout=120)
print(r.stdout)
print("FINALCHECK DONE")
