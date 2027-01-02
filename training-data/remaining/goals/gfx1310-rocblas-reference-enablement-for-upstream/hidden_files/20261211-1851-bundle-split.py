import subprocess
def run(cmd, timeout=120):
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return (p.stdout+p.stderr).strip()
    except Exception as e:
        return f"ERR {e}"
print(run("rm -rf ~/bundle-chunks && mkdir -p ~/bundle-chunks && cd ~/bundle-chunks && base64 ~/gfx1310-rocblas.bundle > bundle.b64 && split -C 60000 bundle.b64 chunk- && ls chunk-* | wc -l && sha256sum ~/gfx1310-rocblas.bundle && wc -c bundle.b64")[:400], flush=True)
print("DONE_BUNDLE_SPLIT", flush=True)
