import subprocess
def run(c, t=40):
    try:
        r = subprocess.run(c, shell=True, capture_output=True, text=True, timeout=t)
        return (r.stdout + r.stderr).strip()
    except Exception as e:
        return "ERR " + str(e)
print("[hb] qtip health recheck")
print("TRY1", run("curl -s -m 20 http://127.0.0.1:8080/health || echo no-answer"))
print("TRY2", run("curl -s -m 20 http://127.0.0.1:8080/v1/models | head -c 200 || echo no-answer"))
print("PROC", run("ps -o pid,etime,stat,cmd -p 1092665 || echo gone"))
print("[hb] done")
