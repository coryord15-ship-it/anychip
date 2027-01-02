import subprocess, os

def run(label, cmd):
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=60)
    print(f"\n===== {label} =====\n$ {cmd}\n{(p.stdout or '') + (p.stderr or '')}\n[exit {p.returncode}]", flush=True)

run("whoami/home", "whoami; echo HOME=$HOME; pwd")
run("ssh dir", "ls -la ~/.ssh/ 2>&1; ls ~/.ssh/ 2>&1")
run("git config", "git config --global --list 2>&1 | head -20; which gh git; gh --version 2>&1 | head -2")
run("ssh test default", "ssh -o BatchMode=yes -o ConnectTimeout=10 -T git@github.com 2>&1 | head -3")
run("ssh test accept-new cory key", "ls ~/.ssh/*.pub 2>/dev/null; GIT_SSH_COMMAND='ssh -o StrictHostKeyChecking=accept-new' ssh -o BatchMode=yes -o ConnectTimeout=10 -T git@github.com 2>&1 | head -3")
run("env tokens", "env | grep -iE 'git|token|proxy' | sed 's/=.*KEY.*/=<redacted>/;s/\\(TOKEN=\\).*/\\1<redacted>/' | head -10")
print("\nRECON DONE", flush=True)
