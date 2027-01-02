"""Scratch proof: 1.0.0 tree -> deliver update -> encoding update,
both through the REAL check_updates() + REAL selfcheck gate."""
import hashlib, json, os, shutil, sys, zipfile

WS = "~/workspace"
ROOT = os.path.join(WS, "pc-worker-verify-scratch2")
shutil.rmtree(ROOT, ignore_errors=True)
os.makedirs(ROOT)
with zipfile.ZipFile(os.path.join(WS, "pc-worker-20261025.zip")) as zf:
    zf.extractall(os.path.join(ROOT, "extract"))
pkg = None
for dp, dn, fn in os.walk(os.path.join(ROOT, "extract")):
    if "worker.py" in fn and "config.json" in fn:
        pkg = dp; break
assert pkg, "package dir not found in shipped zip"
sync = os.path.join(ROOT, "sync"); state = os.path.join(ROOT, "state")
os.makedirs(os.path.join(sync, "control", "payload", "tests"))

sys.path.insert(0, pkg)
import worker as W

def stage(upd_dir):
    ctl = os.path.join(sync, "control")
    for f in os.listdir(os.path.join(ctl, "payload")):
        p = os.path.join(ctl, "payload", f)
        shutil.rmtree(p) if os.path.isdir(p) else os.remove(p)
    src = os.path.join(WS, "pc-worker-20261025", upd_dir)
    for dp, dn, fn in os.walk(os.path.join(src, "payload")):
        for f in fn:
            rel = os.path.relpath(os.path.join(dp, f), os.path.join(src, "payload"))
            dst = os.path.join(ctl, "payload", rel)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copy2(os.path.join(dp, f), dst)
    shutil.copy2(os.path.join(src, "update.json"), os.path.join(ctl, "update.json"))

def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()

w = W.Worker(package_dir=pkg, sync_root=sync, state_dir=state)
stage("control-update-deliver")
assert w.check_updates(), "deliver update not processed"
assert sha(os.path.join(pkg, "worker.py")) == "a607a3e03c6a0a09309c8e531df0dcbc7cb1ce25e32f0141a9ee5500155b617a", "not 1.1.0 after deliver"
print("STAGE 1 OK: 1.0.0 -> 1.1.0-deliver applied, sha matches")
print("  pending_restart attr on the 1.1.0-built instance:", getattr(w, "pending_restart", "<absent - correct: the attribute is born with the 1.1.1 code>"))

stage("control-update-encoding")
assert w.check_updates(), "encoding update not processed"
assert sha(os.path.join(pkg, "worker.py")) == "dac8caecb4ef16113ca18546c4eefcee911b34426b47437c6174e2bbf1359693", "worker.py not at 1.1.1 sha"
print("STAGE 2 OK: 1.1.1-encoding applied through the real gate, sha matches")
print("  last_update:", w.last_update)
print("ALL SCRATCH CHECKS PASSED")

# STAGE 3: prove the 1.1.1 code sets pending_restart when worker.py
# is in an applied update - fresh import of the UPDATED tree.
import importlib.util
spec = importlib.util.spec_from_file_location("worker111", os.path.join(pkg, "worker.py"))
W111 = importlib.util.module_from_spec(spec); spec.loader.exec_module(W111)
sync3 = os.path.join(ROOT, "sync3"); state3 = os.path.join(ROOT, "state3")
os.makedirs(os.path.join(sync3, "control", "payload"))
shutil.copy2(os.path.join(pkg, "worker.py"), os.path.join(sync3, "control", "payload", "worker.py"))
upd = {"version": "1.1.1-selftest", "files": {"worker.py": sha(os.path.join(pkg, "worker.py"))}}
with open(os.path.join(sync3, "control", "update.json"), "w") as fh:
    json.dump(upd, fh)
w3 = W111.Worker(package_dir=pkg, sync_root=sync3, state_dir=state3)
assert w3.check_updates(), "stage-3 update not processed"
assert w3.pending_restart == "1.1.1-selftest", f"pending_restart={w3.pending_restart!r}"
print("STAGE 3 OK: 1.1.1 code sets pending_restart on a worker.py update - self-restart will fire from the loop")
print("ALL SCRATCH CHECKS PASSED")
