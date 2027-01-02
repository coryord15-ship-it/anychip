import os, re, json, subprocess

out = {}
STUDIO = r"~\.unsloth\studio"

# 1) The full "Starting llama-server" line from the newest server log
srv_dir = os.path.join(STUDIO, "logs", "server")
try:
    files = [os.path.join(srv_dir, f) for f in os.listdir(srv_dir)
             if f.lower().endswith(".log")]
    files.sort(key=lambda p: os.path.getmtime(p), reverse=True)
    lines = []
    if files:
        with open(files[0], "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                if "Starting llama-server" in line or "Auto context" in line \
                        or "Auto:" in line:
                    lines.append(line.strip()[:1500])
    out["log_lines"] = lines
except Exception as ex:
    out["log_error"] = str(ex)[:150]

# 2) The live llama-server process command line (ground truth for -c / -ngl)
try:
    r = subprocess.run(
        ["powershell", "-NoProfile", "-NonInteractive", "-Command",
         "Get-CimInstance Win32_Process -Filter \"Name='llama-server.exe'\" | "
         "Select-Object ProcessId, CommandLine | ConvertTo-Json -Compress"],
        capture_output=True, text=True, timeout=30)
    out["llama_process"] = (r.stdout or "").strip()[:2000]
except Exception as ex:
    out["llama_process"] = "ERROR: " + str(ex)[:150]

print(json.dumps(out, indent=1))
