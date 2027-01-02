import json, os, subprocess, sys

def run(cmd, timeout=60):
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return (r.stdout or "") + (r.stderr or "")
    except Exception as e:
        return f"ERR {e}"

def out(kind, **kw):
    print("RESULT " + json.dumps({"kind": kind, **kw}), flush=True)

# Power scheme + PCIe ASPM
out("power_scheme", text=run(["powercfg", "/getactivescheme"]).strip())
q = run(["powercfg", "/query", "SCHEME_CURRENT", "SUB_PCIEXPRESS", "ASPM"])
out("aspm_query", text=q.strip()[-800:])

# Video controllers
ps = run(["powershell", "-NoProfile", "-Command",
          "Get-CimInstance Win32_VideoController | Select-Object Name,DriverVersion | ConvertTo-Json -Compress"], 90)
out("video_controllers", text=ps.strip()[:600])

# Toolchain
for tool in ["cmake", "ninja", "git", "glslc", "python"]:
    out("where_" + tool, text=run(["where", tool]).strip()[:300])
out("vswhere", text=run([r"C:\Program Files (x86)\Microsoft Visual Studio\Installer\vswhere.exe",
                         "-latest", "-property", "installationPath"]).strip()[:200])
out("vulkan_sdk", text=os.environ.get("VULKAN_SDK", ""))

# Existing llama.cpp trees
for d in [r"D:\tools", r"D:\tools\llamacpp-vulkan-current"]:
    try:
        items = sorted(os.listdir(d))[:60]
    except Exception as e:
        items = [f"ERR {e}"]
    out("listdir", dir=d, items=items)
tree = r"D:\tools\llamacpp-vulkan-current"
out("tree_git", text=run(["git", "-C", tree, "log", "--oneline", "-1"], 30).strip()[:200] if os.path.isdir(tree) else "no tree")
for exe in ["llama-bench.exe", "llama-server.exe", "llama-cli.exe"]:
    p = os.path.join(tree, exe)
    alt = os.path.join(tree, "build", "bin", "Release", exe)
    out("exe", name=exe, root=os.path.isfile(p), buildbin=os.path.isfile(alt))

# Devices via existing build
bench = None
for cand in [os.path.join(tree, "llama-bench.exe"),
             os.path.join(tree, "build", "bin", "Release", "llama-bench.exe")]:
    if os.path.isfile(cand):
        bench = cand
        break
if bench:
    out("list_devices", text=run([bench, "--list-devices"], 120).strip()[:1200])
else:
    out("list_devices", text="no llama-bench found")

# Models
for d in [r"D:\models\llm", r"D:\models\work"]:
    try:
        items = []
        for n in sorted(os.listdir(d))[:40]:
            p = os.path.join(d, n)
            items.append(n + ("/" if os.path.isdir(p) else f" ({os.path.getsize(p)//2**20} MB)"))
    except Exception as e:
        items = [f"ERR {e}"]
    out("models", dir=d, items=items)
hits = []
for root in [r"D:\models", r"D:\tools"]:
    for dp, dns, fns in os.walk(root):
        if dp.count("\\") - root.count("\\") > 3:
            dns[:] = []
        for f in fns:
            if "qwen3.5" in f.lower() and f.lower().endswith(".gguf"):
                hits.append(os.path.join(dp, f))
out("qwen35_gguf_hits", hits=hits[:10])

# Disk free + stray processes
import shutil
for drv in ["C:\\", "D:\\"]:
    try:
        u = shutil.disk_usage(drv)
        out("disk", drive=drv, free_gb=round(u.free / 2**30, 1))
    except Exception as e:
        out("disk", drive=drv, err=str(e))
out("llama_procs", text=run(["powershell", "-NoProfile", "-Command",
    "Get-Process | Where-Object {$_.ProcessName -like 'llama*'} | Select-Object -ExpandProperty ProcessName"], 60).strip()[:200])
out("cpu", text=run(["powershell", "-NoProfile", "-Command",
    "(Get-CimInstance Win32_Processor).Name"], 60).strip()[:120])
print("PROGRESS label=recon done=1 total=1 value=done", flush=True)
