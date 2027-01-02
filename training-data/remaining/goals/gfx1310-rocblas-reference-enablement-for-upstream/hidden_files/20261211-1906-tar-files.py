import subprocess
def run(cmd, timeout=300):
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return (p.stdout+p.stderr).strip()
    except Exception as e:
        return f"ERR {e}"
print(run("cd ~/src/rocm-libraries-1310 && git diff --name-only a834f960..gfx1310-rocblas > /tmp/changed-files.txt && wc -l /tmp/changed-files.txt && tar -czf ~/gfx1310-files.tgz -T /tmp/changed-files.txt && ls -la ~/gfx1310-files.tgz && sha256sum ~/gfx1310-files.tgz")[:500], flush=True)
print(run("cd ~/src/rocm-libraries-1310 && while read f; do du -h \"$f\"; done < /tmp/changed-files.txt | sort -rh | head -6")[:600], flush=True)
print("DONE_TAR_FILES", flush=True)
