import subprocess

SHA = "280627fcd78760214574cec2175456fb2f764347"

def run(label, cmd, timeout=90):
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    print(f"\n===== {label} =====\n$ {cmd}\n{((p.stdout or '') + (p.stderr or ''))[:1200]}\n[exit {p.returncode}]", flush=True)

run("curl repo page", "curl -s -o /dev/null -w '%{http_code}\n' https://github.com/coryord15-ship-it/anychip")
run("curl tarball head", f"curl -sIL -o /dev/null -w '%{{http_code}} %{{url_effective}}\n' https://github.com/coryord15-ship-it/anychip/archive/{SHA}.tar.gz")
run("git ls-remote https noprompt", "GIT_TERMINAL_PROMPT=0 git ls-remote https://github.com/coryord15-ship-it/anychip.git HEAD 2>&1 | head -3")
print("\nRECON2 DONE", flush=True)
