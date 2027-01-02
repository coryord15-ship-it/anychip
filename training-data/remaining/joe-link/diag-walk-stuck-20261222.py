import subprocess, json, time, os

def ps(script, timeout=60):
    r = subprocess.run(["powershell","-NoProfile","-Command",script],
                       capture_output=True, text=True, timeout=timeout)
    return (r.stdout or "") + (("\nERR:" + r.stderr) if r.stderr else "")

print("=== SYOPHYTE PROCESSES (two CPU samples, 6s apart) ===", flush=True)
script1 = r"""
$ps = Get-CimInstance Win32_Process | Where-Object { $_.Name -match 'syophyte' -or $_.ExecutablePath -match 'syophyte' -or $_.CommandLine -match 'syophyte' }
foreach ($p in $ps) {
  $gp = Get-Process -Id $p.ProcessId -ErrorAction SilentlyContinue
  [PSCustomObject]@{
    PID = $p.ProcessId
    Name = $p.Name
    Path = $p.ExecutablePath
    Cmd = $p.CommandLine
    CPU_s = if ($gp) { [math]::Round($gp.CPU,1) } else { -1 }
    WS_MB = if ($gp) { [math]::Round($gp.WorkingSet64/1MB,0) } else { -1 }
    Start = if ($gp) { $gp.StartTime.ToString('HH:mm:ss') } else { '?' }
    Responding = if ($gp) { $gp.Responding } else { '?' }
    Window = if ($gp) { $gp.MainWindowTitle } else { '' }
  } | ConvertTo-Json -Compress
}
"""
print(ps(script1), flush=True)
time.sleep(6)
print("--- sample 2 ---", flush=True)
print(ps(script1), flush=True)

print("=== GPU ENGINE UTIL (per-process, best effort) ===", flush=True)
gpu = r"""
try {
  $c = Get-Counter '\GPU Engine(*)\Utilization Percentage' -SampleInterval 1 -MaxSamples 2 -ErrorAction Stop
  $c.CounterSamples | Where-Object { $_.CookedValue -gt 0.5 } | ForEach-Object { "$($_.InstanceName) = $([math]::Round($_.CookedValue,1))%" } | Sort-Object -Unique
} catch { "GPU counter failed: $($_.Exception.Message)" }
try {
  $m = Get-Counter '\GPU Process Memory(*)\Local Usage' -ErrorAction Stop
  $m.CounterSamples | Where-Object { $_.CookedValue -gt 100MB } | ForEach-Object { "$($_.InstanceName) = $([math]::Round($_.CookedValue/1MB,0)) MB" }
} catch { "GPU mem counter failed: $($_.Exception.Message)" }
"""
print(ps(gpu, timeout=90), flush=True)

print("=== TOP CPU PROCESSES ===", flush=True)
print(ps(r"Get-Process | Sort-Object CPU -Descending | Select-Object -First 8 Id,ProcessName,@{n='CPU_s';e={[math]::Round($_.CPU,0)}},@{n='WS_MB';e={[math]::Round($_.WorkingSet64/1MB,0)}} | Format-Table -AutoSize | Out-String"), flush=True)

print("=== LAUNCHER builds.txt ===", flush=True)
bt = r"E:\sp-src\walk-launcher\builds.txt"
try:
    print(open(bt, encoding="utf-8", errors="replace").read(), flush=True)
except Exception as e:
    print("builds.txt read failed:", e, flush=True)

print("=== GLASS SCENE FOLDER ===", flush=True)
def listing(path):
    if not os.path.isdir(path):
        print("MISSING DIR:", path, flush=True); return
    for n in sorted(os.listdir(path)):
        fp = os.path.join(path, n)
        try:
            st = os.stat(fp)
            print(f"{n}\t{st.st_size}\t{time.strftime('%m-%d %H:%M', time.localtime(st.st_mtime))}", flush=True)
        except Exception as e:
            print(n, "stat err", e, flush=True)
listing(r"E:\sp-src\glass-rt-dial-20261221\scene-glassdial")
print("=== GLASS TREE ROOT (exe check) ===", flush=True)
listing(r"E:\sp-src\glass-rt-dial-20261221")
print("=== recent .log/.txt under glass tree (last 2h) ===", flush=True)
now = time.time()
for root, dirs, files in os.walk(r"E:\sp-src\glass-rt-dial-20261221"):
    dirs[:] = [d for d in dirs if d not in ("backup-default",)]
    for f in files:
        if f.lower().endswith((".log", ".txt", ".err")):
            fp = os.path.join(root, f)
            try:
                st = os.stat(fp)
                if now - st.st_mtime < 7200:
                    print(fp, st.st_size, time.strftime("%H:%M:%S", time.localtime(st.st_mtime)), flush=True)
            except Exception:
                pass
print("DIAG DONE", flush=True)
