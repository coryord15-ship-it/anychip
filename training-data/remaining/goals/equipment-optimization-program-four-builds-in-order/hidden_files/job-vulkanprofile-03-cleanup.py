import subprocess, time
def run(c, t=30):
    try:
        r = subprocess.run(c, shell=True, capture_output=True, text=True, timeout=t)
        return (r.stdout + r.stderr).strip()
    except Exception as e:
        return "ERR " + str(e)
print("[hb] cleanup verify start")
print("VK_SERVER_PROCS", run("pgrep -af 'build-vulkan/bin/llama-server' || echo none"))
print("KILL_1093896", run("kill 1093896 2>/dev/null; sleep 4; kill -0 1093896 2>/dev/null && echo STILL-ALIVE || echo dead"))
print("HEALTH_8081", run("curl -s -m 4 http://127.0.0.1:8081/health || echo no-answer-expected"))
print("LISTDEV_PIN1_AFTER\n" + run("GGML_VK_VISIBLE_DEVICES=1 ~/src/llama.cpp/build-vulkan/bin/llama-bench --list-devices 2>&1 | tail -2", 90))
print("QTIP_HIP", run("pgrep -af 'build-hip-mgr/bin/llama-server' || echo none"))
print("HEALTH_8080", run("curl -s -m 5 http://127.0.0.1:8080/health || echo no-answer"))
print("[hb] cleanup verify done")
