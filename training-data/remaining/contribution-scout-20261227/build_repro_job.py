# Build the filled Joe Link job body for the #18474 repro from the surviving
# run_body.py + repro18474.py. Fixes vs the original worker's draft:
#  1. __TORCH_PY__ was never resolved -> replaced with an on-box finder.
#     v1 of the finder (fired Dec 29, job 20261229-041645-repro-18474) had two
#     defects: it called emit() before run_body.py defines it (NameError ate
#     the run), and it kept no record of why candidates failed. v2 resolves
#     PY after emit() exists, tries the proven #193658 nightly venv first
#     (torch 2.15.0+rocm10.2.0, GPU-gated on this box Dec 28), and records a
#     per-candidate attempt log (rc / stderr tail) emitted with the result.
#  2. Post-run sanity wrapped in try/except: on a wedged GPU the sanity
#     subprocess can itself hang; an uncaught TimeoutExpired would have
#     eaten the run record.
#  3. amd-smi baseline call gets a timeout for the same reason.
import pathlib

here = pathlib.Path(__file__).parent
body = (here / "run_body.py").read_text()
repro = (here / "repro18474.py").read_text()

finder_def = '''
import glob
ATTEMPTS = []
def find_torch_python():
    cands = [r"D:\\tools\\fix193658-nightly-venv\\Scripts\\python.exe",
             r"D:\\tools\\issue2-stock-venv\\Scripts\\python.exe",
             r"D:\\YourProject\\gpu-driver-research\\windows\\venv-rocm10\\Scripts\\python.exe"]
    for pat in (r"D:\\tools\\*\\Scripts\\python.exe", r"D:\\*\\Scripts\\python.exe",
                r"C:\\Python*\\python.exe"):
        cands.extend(glob.glob(pat))
    cands.append(sys.executable)
    seen = set()
    for py in cands:
        if py in seen or not os.path.exists(py):
            continue
        seen.add(py)
        try:
            out = subprocess.run(
                [py, "-c", "import torch, json; print(json.dumps({'v': torch.__version__, 'hip': torch.version.hip}))"],
                capture_output=True, text=True, timeout=180)
            tail = ((out.stderr or "").strip().splitlines() or [""])[-1][:200]
            info = None
            if out.returncode == 0:
                try:
                    info = json.loads(out.stdout.strip().splitlines()[-1])
                except Exception:
                    info = None
            ATTEMPTS.append({"path": py, "rc": out.returncode, "info": info, "err_tail": tail})
            if info and info.get("hip"):
                return py
        except Exception as e:
            ATTEMPTS.append({"path": py, "rc": None, "info": None,
                             "err_tail": f"{type(e).__name__}: {e}"[:200]})
    return None

PY = None  # resolved after emit() is defined, below
'''

resolve_call = '''
PY = find_torch_python()
emit("torch_search", attempts=ATTEMPTS)
if PY is None:
    emit("fatal", error="no Windows python with torch+HIP found; nothing installed, stopping")
    print("PROGRESS label=repro18474 done=1 total=1 value=blocked", flush=True)
    sys.exit(3)
emit("torch_python", path=PY)
'''

assert "__TORCH_PY__" in body and "__REPRO_SRC__" in body
body = body.replace("PY = __TORCH_PY__", finder_def.strip())
body = body.replace("__REPRO_SRC__", repr(repro))
emit_def = '''def emit(kind, **kw):
    print(json.dumps({"kind": kind, **kw}), flush=True)'''
assert emit_def in body
body = body.replace(emit_def, emit_def + "\n" + resolve_call.strip(), 1)
body = body.replace('rr = subprocess.run([smi, "static", "--asic"], capture_output=True, text=True)',
                    'rr = subprocess.run([smi, "static", "--asic"], capture_output=True, text=True, timeout=60)')
old_sanity = '''san = subprocess.run([PY, "-c",
                      "import torch;print([torch.cuda.get_device_name(i) "
                      "for i in range(torch.cuda.device_count())]);"
                      "print(torch.cuda.mem_get_info(0))"],
                     capture_output=True, text=True, timeout=120)
emit("post_sanity", rc=san.returncode, out=(san.stdout or "")[:400],
     err=(san.stderr or "")[-300:])'''
new_sanity = '''try:
    san = subprocess.run([PY, "-c",
                          "import torch;print([torch.cuda.get_device_name(i) "
                          "for i in range(torch.cuda.device_count())]);"
                          "print(torch.cuda.mem_get_info(0))"],
                         capture_output=True, text=True, timeout=120)
    emit("post_sanity", rc=san.returncode, out=(san.stdout or "")[:400],
         err=(san.stderr or "")[-300:])
except Exception as e:
    emit("post_sanity", error=f"{type(e).__name__}: {e} (GPU may be wedged)")'''
assert old_sanity in body
body = body.replace(old_sanity, new_sanity)

out = here / "repro18474_job_filled.py"
out.write_text(body)
print("wrote", out, len(body), "chars")
