import json, os

def out(kind, **kw):
    print("RESULT " + json.dumps({"kind": kind, **kw}), flush=True)

def listdir(p, n=30):
    try:
        return sorted(os.listdir(p))[:n]
    except Exception as e:
        return [f"ERR {e}"]

out("c_vulkansdk", items=listdir(r"C:\VulkanSDK"))
log = r"D:\tools\VulkanSDK\InstallationLog.txt"
if os.path.isfile(log):
    with open(log, errors="replace") as f:
        out("install_log_tail", text=f.read()[-1500:])
# bounded search for a real vulkan-1.lib
hits = []
for root in [r"C:\VulkanSDK", r"D:\tools", r"C:\Program Files (x86)\Windows Kits"]:
    if not os.path.isdir(root):
        continue
    for dp, dns, fns in os.walk(root):
        if dp.count("\\") - root.count("\\") > 5:
            dns[:] = []
        for f in fns:
            if f.lower() == "vulkan-1.lib":
                hits.append(os.path.join(dp, f))
out("vulkan_lib_hits", hits=hits[:10])
out("system32_loader", v=os.path.isfile(r"C:\Windows\System32\vulkan-1.dll"))
print("PROGRESS label=debugsdk2 done=1 total=1 value=done", flush=True)
