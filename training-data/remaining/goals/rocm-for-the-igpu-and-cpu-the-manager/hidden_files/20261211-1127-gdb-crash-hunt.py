#!/usr/bin/env python3
"""Dig: run the patched bench (gpt-oss on the iGPU, manager
flag ON) under gdb in batch mode. On the crash, dump every
thread's backtrace - the faulting frame names the exact
call that kills MoE on gfx1036. Clean gate first."""
import subprocess, time, os

WORK = "~/joe-link/gap-probe"
BIN = "~/src/llama.cpp/build-hip-mgr/bin/llama-bench"
MODEL = "~/.lmstudio/models/lmstudio-community/gpt-oss-20b-GGUF/gpt-oss-20b-MXFP4.gguf"

def run(cmd, timeout=120, extra_env=None):
    env = dict(os.environ)
    env["PATH"] = "/opt/rocm/bin:" + env.get("PATH", "")
    if extra_env:
        env.update(extra_env)
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, env=env)
        return p.returncode, (p.stdout + p.stderr).strip()
    except subprocess.TimeoutExpired:
        return -99, "TIMEOUT"

def gpu_used(idx):
    rc, out = run(f"rocm-smi --showmeminfo vram 2>/dev/null | sed -n 's/.*GPU\\[{idx}\\].*Used Memory.*: \\([0-9]*\\).*/\\1/p' | head -1", 30)
    try:
        return int(out)
    except Exception:
        return -1

rc, gdbv = run("which gdb && gdb --version | head -1", 30)
print("GDB: " + gdbv.replace("\n", " | "), flush=True)

u0, u1, u2 = gpu_used(0), gpu_used(1), gpu_used(2)
procs = run("pgrep -a -f '[l]lama|[g]gml-rpc' | head -3", 30)[1]
clean = (0 <= u0 < 1_500_000_000) and (0 <= u1 < 500_000_000) and (0 <= u2 < 500_000_000) and not procs
print(f"BASELINE gpu0={u0} gpu1={u1} gpu2={u2} procs=[{procs}] CLEAN_GATE: {'PASS' if clean else 'DIRTY'}", flush=True)

if clean and "gdb" in gdbv:
    logpath = os.path.join(WORK, "mgr-gdb.log")
    env = dict(os.environ)
    env["PATH"] = "/opt/rocm/bin:" + env.get("PATH", "")
    env["HIP_VISIBLE_DEVICES"] = "2"
    env["GGML_MGR_IGPU"] = "1"
    cmd = ("gdb -batch -nx "
           "-ex 'set pagination off' -ex 'set confirm off' "
           f"-ex run -ex 'echo \\n===SIGNAL===\\n' -ex 'info signal' "
           "-ex 'echo \\n===BT ALL===\\n' -ex 'thread apply all bt 22' "
           "-ex 'echo \\n===REGISTERS===\\n' -ex 'info registers rip rsp rdi rsi' "
           f"--args {BIN} -m {MODEL} -ngl 99 -p 32 -n 8")
    t0 = time.time()
    with open(logpath, "w") as lf:
        p = subprocess.Popen(cmd, shell=True, stdout=lf, stderr=subprocess.STDOUT, env=env)
        while p.poll() is None:
            el = time.time() - t0
            if el > 500:
                p.kill()
                print("GDB_RUN: killed at 500s cap", flush=True)
                break
            print(f"PROGRESS GDB {int(el)}s igpu_used={gpu_used(2)}", flush=True)
            try:
                p.wait(timeout=30)
            except subprocess.TimeoutExpired:
                pass
    print(f"GDB_RC: {p.returncode} elapsed={int(time.time()-t0)}s", flush=True)
    txt = open(logpath).read()
    lines = [l for l in txt.splitlines() if "TensileLibrary" not in l]
    keep = []
    for i, l in enumerate(lines):
        if ("===SIGNAL===" in l or "===BT" in l or "===REGISTERS===" in l
                or l.startswith("#") or "SIGABRT" in l or "SIGSEGV" in l
                or "received signal" in l or "assert" in l.lower()
                or "error" in l.lower() and "ggml" in l.lower()):
            keep.append(l)
    print("GDB_FINDINGS:\n" + "\n".join(keep[-90:])[:3500], flush=True)
print("DONE_GDB_HUNT", flush=True)
