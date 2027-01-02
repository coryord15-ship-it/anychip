import subprocess, os, time, json, urllib.request
OUT = "~/qtip-vulkan-smoke"; os.makedirs(OUT, exist_ok=True)
def run(c, t=30):
    try:
        r = subprocess.run(c, shell=True, capture_output=True, text=True, timeout=t)
        return (r.stdout + r.stderr).strip()
    except Exception as e:
        return "ERR " + str(e)
print("[hb] vulkanprofile smoke start")
import base64
open("~/qtip-vulkan-launch.sh", "wb").write(base64.b64decode("__SCRIPT_B64__"))
run("chmod +x ~/qtip-vulkan-launch.sh")
print("SCRIPT_INSTALLED", run("bash -n ~/qtip-vulkan-launch.sh && echo syntax-ok; wc -c ~/qtip-vulkan-launch.sh"))
# Q-tip HIP server BEFORE (must be untouched at the end)
before = run("pgrep -af 'build-hip-mgr/bin/llama-server' || echo none")
print("QTIP_BEFORE", before)
print("PWR5700", run("sudo -n bash -c 'echo on > /sys/bus/pci/devices/0000:07:00.0/power/control; echo on > /sys/bus/pci/devices/0000:07:00.1/power/control' ; cat /sys/bus/pci/devices/0000:07:00.0/power/control /sys/bus/pci/devices/0000:07:00.1/power/control"))
env = dict(os.environ)
env["QTIP_VK_DEVICE"] = "1"
env["QTIP_VK_NAME"] = "RX 5700 XT"
env["QTIP_MODEL"] = "__MODEL05B__"
env["QTIP_PORT"] = "8081"
logf = open(OUT + "/server.log", "wb")
p = subprocess.Popen(["bash", "~/qtip-vulkan-launch.sh"], stdout=logf, stderr=subprocess.STDOUT, env=env, start_new_session=True, cwd=OUT)
open(OUT + "/server.pid", "w").write(str(p.pid))
print("SMOKE_PID", p.pid)
dests = set(); ok = False
for i in range(36):
    time.sleep(10)
    ss = run("ss -tnp 2>/dev/null | grep -E '8081|llama' || true")
    for line in ss.splitlines():
        for tok in line.split():
            if ":" in tok and not tok.startswith(("127.0.0.1", "[::1]", "0.0.0.0", "[::]")):
                dests.add(tok)
    h = run("curl -s -m 4 http://127.0.0.1:8081/health || echo no")
    if '"status":"ok"' in h.replace(" ", "") or '"status": "ok"' in h:
        ok = True; print("HEALTH_OK after", (i + 1) * 10, "s"); break
    if run(f"kill -0 {p.pid} 2>/dev/null && echo alive || echo dead") == "dead":
        print("SMOKE_SERVER_DIED"); break
print("HEALTH", ok)
if ok:
    body = json.dumps({"prompt": "The capital of France is Paris. The capital of Germany is", "temperature": 0, "n_predict": 48, "seed": 42}).encode()
    req = urllib.request.Request("http://127.0.0.1:8081/completion", data=body, headers={"Content-Type": "application/json"})
    try:
        resp = json.loads(urllib.request.urlopen(req, timeout=300).read())
        print("CONTENT", repr(resp.get("content", "")[:120]))
        print("TIMINGS", json.dumps(resp.get("timings", {})))
    except Exception as e:
        print("COMPLETION_ERR", e)
print("NETWATCH_DESTS", sorted(dests) if dests else "none-nonloopback")
print("KILL_SMOKE", run(f"kill {p.pid} 2>/dev/null; sleep 3; kill -0 {p.pid} 2>/dev/null && echo STILL-ALIVE || echo dead"))
after = run("pgrep -af 'build-hip-mgr/bin/llama-server' || echo none")
print("QTIP_AFTER", after)
print("QTIP_HEALTH_8080", run("curl -s -m 5 http://127.0.0.1:8080/health || echo no-answer"))
print("LOG_TAIL", run(f"tail -5 {OUT}/server.log"))
print("[hb] vulkanprofile smoke done")
