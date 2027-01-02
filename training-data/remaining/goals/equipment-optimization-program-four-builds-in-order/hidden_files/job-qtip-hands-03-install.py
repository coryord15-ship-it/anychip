import base64, os, subprocess, sys, time, urllib.request
FILES = {
    "tools.py": "TRAINING_PAYLOAD payloads/853878bb05953003.b64.txt",
    "hands.py": "TRAINING_PAYLOAD payloads/57fd94a559d4127a.b64.txt",
    "selftest.py": "TRAINING_PAYLOAD payloads/97f2d3e90e2a200b.b64.txt",
    "README.md": "TRAINING_PAYLOAD payloads/2449201c7abf4e9c.b64.txt",
    "qtip-up.sh": "TRAINING_PAYLOAD payloads/bd38784578f5af74.b64.txt",
    "qtip-down.sh": "TRAINING_PAYLOAD payloads/11212a123e835063.b64.txt",
    "run-hands.sh": "TRAINING_PAYLOAD payloads/8fd9040127dd3014.b64.txt",
}
DEST = os.path.expanduser("~/qtip-hands")
os.makedirs(DEST, exist_ok=True)
for name, b64 in FILES.items():
    p = os.path.join(DEST, name)
    open(p, "wb").write(base64.b64decode(b64))
    print("WROTE", p, os.path.getsize(p), flush=True)
for name in ("qtip-up.sh", "qtip-down.sh", "run-hands.sh", "hands.py", "tools.py", "selftest.py"):
    os.chmod(os.path.join(DEST, name), 0o755)
print("=== self-test on the box (model DOWN, mocked) ===", flush=True)
r = subprocess.run([sys.executable, "selftest.py"], cwd=DEST, capture_output=True, text=True, timeout=300)
print(r.stdout[-5000:]); print(r.stderr[-1000:])
print("SELFTEST_RC", r.returncode, flush=True)
print("=== Q-tip still down? ===", flush=True)
r = subprocess.run("pgrep -af llama-server || echo NO_LLAMA_SERVER; ss -tln 2>/dev/null | grep :8080 || echo PORT_8080_FREE", shell=True, capture_output=True, text=True)
print(r.stdout, flush=True)
print("=== watch tab live? ===", flush=True)
for i in range(12):
    try:
        html = urllib.request.urlopen("http://127.0.0.1:8799/watch", timeout=10).read().decode("utf-8", "replace")
        print("Q-TIP HANDS in watch page:", "Q-TIP HANDS" in html, "| tabOptHands:", "tabOptHands" in html, flush=True)
        break
    except Exception as e:
        print("watch fetch retry", i, e, flush=True); time.sleep(10)
print("[done] qtip-hands-03-install")
