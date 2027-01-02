#!/usr/bin/env python3
"""Stage 4h: stop fighting gdb variable scope - instrument
ggml_backend_sched_backend_from_buffer with an env-gated
debug print (GGML_MGR_DEBUG) that fires exactly on the
abort-bound case (op==tensor, tensor pre-allocated, no
backend matched). It prints n_backends and, per backend,
the device name and both check results. Rebuild + run."""
import subprocess, time, os

WORK = "~/joe-link/gap-probe"
BE = "~/src/llama.cpp/ggml/src/ggml-backend.cpp"
BLD = "~/src/llama.cpp/build-hip-mgr"
LOG = os.path.join(WORK, "stage4h-server.log")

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

src = open(BE).read()
if "MGRDBG" in src:
    print("ALREADY_INSTRUMENTED", flush=True)
else:
    anchor = """    // find highest prio backend that supports the buffer type and the op
    for (int i = 0; i < sched->n_backends; i++) {
        if (ggml_backend_supports_buft(sched->backends[i], buffer->buft) &&
            ggml_backend_supports_op(sched->backends[i], op)) {
            return i;
        }
    }
"""
    if src.count(anchor) != 1:
        print(f"ANCHOR_COUNT={src.count(anchor)} PATCH_ABORTED", flush=True)
        print("DONE_STAGE4H", flush=True)
        raise SystemExit(0)
    dbg = anchor + """    if (getenv("GGML_MGR_DEBUG") != nullptr && op == tensor) {
        fprintf(stderr, "MGRDBG FAIL tensor=%s op=%s n_backends=%d\\n", tensor->name, ggml_op_name(op->op), sched->n_backends);
        for (int i = 0; i < sched->n_backends; i++) {
            fprintf(stderr, "MGRDBG  backend %d dev=%s buft_ok=%d op_ok=%d\\n", i,
                ggml_backend_dev_name(ggml_backend_get_device(sched->backends[i])),
                (int) ggml_backend_supports_buft(sched->backends[i], buffer->buft),
                (int) ggml_backend_supports_op(sched->backends[i], op));
        }
    }
"""
    src = src.replace(anchor, dbg)
    for inc in ("<cstdio>", "<cstdlib>"):
        if f"#include {inc}" not in src:
            first = src.index("#include")
            eol = src.index("\n", first)
            src = src[:eol + 1] + f"#include {inc}\n" + src[eol + 1:]
            print(f"ADDED_INCLUDE {inc}", flush=True)
    open(BE, "w").write(src)
    print("INSTRUMENTED", flush=True)
rc, out = run("cd ~/src/llama.cpp && git diff --stat", 30)
print("DIFF_STAT: " + out.replace("\n", " | "), flush=True)

logpath = os.path.join(WORK, "mgr-rebuild3.log")
t0 = time.time()
with open(logpath, "w") as lf:
    p = subprocess.Popen(f"cmake --build {BLD} -j 16", shell=True, stdout=lf, stderr=subprocess.STDOUT)
    while p.poll() is None:
        el = time.time() - t0
        if el > 2400:
            p.kill()
            break
        print(f"PROGRESS REBUILD {int(el)}s", flush=True)
        try:
            p.wait(timeout=45)
        except subprocess.TimeoutExpired:
            pass
print(f"REBUILD_RC: {p.returncode} elapsed={int(time.time()-t0)}s", flush=True)
if p.returncode != 0:
    rc, out = run(f"grep -aiE 'error' {logpath} | head -6", 30)
    print("BUILD_ERRORS:\n" + out[:900], flush=True)
    print("DONE_STAGE4H", flush=True)
    raise SystemExit(0)

run("pkill -f 'llama-server'; sleep 3; true", 40)
MODEL = "~/.lmstudio/models/unsloth/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"
SRV = BLD + "/bin/llama-server"
env = dict(os.environ)
env["PATH"] = "/opt/rocm/bin:" + env.get("PATH", "")
env["HIP_VISIBLE_DEVICES"] = "0,2"
env["GGML_MGR_IGPU"] = "1"
env["GGML_MGR_DEBUG"] = "1"
env["LD_LIBRARY_PATH"] = "~/rocblas-combo-install/lib"
cmd = (f"{SRV} -m {MODEL} -ngl 99 --fit off "
       f"-ot 'blk\\.([0-9])\\.ffn_.*_exps=ROCm1' "
       f"-ot 'blk\\.([1-3][0-9])\\.ffn_.*_exps=CPU' "
       f"-c 4096 --cache-type-k q8_0 --cache-type-v q8_0 --flash-attn on --port 8080")
with open(LOG, "w") as lf:
    srv = subprocess.Popen(f"setsid nohup {cmd} >> {LOG} 2>&1 & echo $!", shell=True, stdout=subprocess.PIPE, text=True, env=env)
    pid = srv.communicate()[0].strip()
print(f"SERVER_LAUNCHED pid={pid}", flush=True)
deadline = time.time() + 420
while time.time() < deadline:
    if "ALIVE" not in run(f"kill -0 {pid} 2>/dev/null && echo ALIVE", 15)[1]:
        print("SERVER_EXITED", flush=True)
        break
    time.sleep(15)
else:
    print("SERVER_STILL_UP_AFTER_420s", flush=True)
rc, out = run(f"grep -a 'MGRDBG' {LOG} | head -24", 30)
print("MGRDBG_LINES:\n" + out[:2400], flush=True)
rc, out = run(f"grep -av TensileLibrary {LOG} | tail -4", 30)
print("LOG_TAIL:\n" + out[:700], flush=True)
run("pkill -f 'llama-server'; sleep 5; pkill -9 -f 'llama-server'; true", 60)
print("DONE_STAGE4H", flush=True)
