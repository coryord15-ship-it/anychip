import subprocess, time

CMD = "cd /tmp/ac-dbg && sed -n 3p results.jsonl && python3 -m json.tool summary.json | head -60"

print("running verbatim via bash -lc; start:", time.strftime("%H:%M:%S"), flush=True)
p = subprocess.Popen(["bash", "-lc", CMD], stdout=subprocess.PIPE,
                     stderr=subprocess.STDOUT, text=True, bufsize=1)
for line in p.stdout:
    print(line, end="", flush=True)
p.wait()
print("outer exit:", p.returncode, flush=True)
print("done", flush=True)
