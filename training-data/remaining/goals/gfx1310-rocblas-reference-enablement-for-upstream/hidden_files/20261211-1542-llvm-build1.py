import subprocess
def run(cmd, timeout=6900):
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return p.returncode, (p.stdout+p.stderr).strip()
    except subprocess.TimeoutExpired:
        return -99, "TIMEOUT"
BD = "~/src/llvm-staging-build"
rc, out = run("df -h ~ | tail -1; nproc; free -g | head -2", timeout=60)
print("BOX: " + out.replace("\n", " | "), flush=True)
rc, out = run(f"pgrep -a llama-server | head -3; echo QTIP_CHECK_RC=$?", timeout=60)
print("QTIP: " + (out if out else "(no llama-server)"), flush=True)
# Full build. Ninja is incremental: if the 2h agent cap cuts this off,
# a re-submit of this same script resumes where it left off.
rc, out = run(f"cd {BD} && ~/tools/cmake-3.31.6-linux-x86_64/bin/cmake --build . -j 10 > {BD}/build.log 2>&1; echo BUILD_RC=$?", timeout=6900)
print(out[-400:], flush=True)
rc, tail = run(f"tail -15 {BD}/build.log")
print("BUILD_TAIL:\n" + tail[:1200], flush=True)
rc, out = run(f"ls -la {BD}/bin/clang {BD}/bin/lld 2>&1 | head -5; du -sh {BD} 2>/dev/null", timeout=120)
print("ARTIFACTS:\n" + out, flush=True)
print("DONE_LLVM_BUILD1", flush=True)
