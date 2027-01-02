import subprocess

for img in ("test-backend-ops.exe", "llama-server.exe", "llama-bench.exe", "llama-cli.exe"):
    r = subprocess.run(["tasklist", "/FI", f"IMAGENAME eq {img}"], capture_output=True, text=True, timeout=30)
    lines = [l for l in (r.stdout or "").split("\n") if img.split(".")[0] in l]
    print(img, "->", lines if lines else "not running")
print("CLEANUP CHECK DONE")
