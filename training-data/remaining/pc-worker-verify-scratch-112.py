"""Scratch proof for the 1.1.2 ship: a PRISTINE 1.1.1 worker
absorbs control-update-encoding2 through its REAL check_updates
+ selfcheck gate, and sets pending_restart (so the live process
will restart itself into 1.1.2 - no manual relaunch)."""
import hashlib, importlib.util, json, os, shutil, sys

WS = "~/workspace"
PKG_SRC = os.path.join(WS, "pc-worker-20261025")
ROOT = os.path.join(WS, "pc-worker-verify-scratch-112")
shutil.rmtree(ROOT, ignore_errors=True)
os.makedirs(ROOT)
pkg = os.path.join(ROOT, "pkg")
ignore = shutil.ignore_patterns("state", "local-mirror", "__pycache__",
                                "control-update-*", ".venv")
shutil.copytree(PKG_SRC, pkg, ignore=ignore)
# Rewind the four versioned files to pristine 1.1.1.
for rel in ("worker.py", "README.md", "MANIFEST.md",
            os.path.join("tests", "test_worker.py")):
    shutil.copy2(os.path.join(PKG_SRC, "control-update-encoding",
                              "payload", rel),
                 os.path.join(pkg, rel))

def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()

assert sha(os.path.join(pkg, "worker.py")) == \
    "dac8caecb4ef16113ca18546c4eefcee911b34426b47437c6174e2bbf1359693", \
    "scratch tree is not pristine 1.1.1"
spec = importlib.util.spec_from_file_location(
    "worker111_scratch", os.path.join(pkg, "worker.py"))
W = importlib.util.module_from_spec(spec)
spec.loader.exec_module(W)
assert W.WORKER_VERSION == "1.1.1", W.WORKER_VERSION
print("scratch tree: pristine worker 1.1.1 confirmed")

sync = os.path.join(ROOT, "sync")
state = os.path.join(ROOT, "state")
ctl = os.path.join(sync, "control", "payload", "tests")
os.makedirs(ctl)
upd_src = os.path.join(PKG_SRC, "control-update-encoding2")
for rel in ("worker.py", "README.md", "MANIFEST.md"):
    shutil.copy2(os.path.join(upd_src, "payload", rel),
                 os.path.join(sync, "control", "payload", rel))
shutil.copy2(os.path.join(upd_src, "payload", "tests",
                          "test_worker.py"), ctl)
shutil.copy2(os.path.join(upd_src, "update.json"),
             os.path.join(sync, "control", "update.json"))

w = W.Worker(package_dir=pkg, sync_root=sync, state_dir=state)
assert not w.degraded
assert w.check_updates(), "encoding2 update was not processed"
new_sha = sha(os.path.join(pkg, "worker.py"))
assert new_sha == \
    "711cee704052090ea9552865fba6684124f4552e451352a3d7bdb449746d30a6", new_sha
print("update applied through the real gate; worker.py sha:", new_sha)
print("last_update:", w.last_update)
assert w.pending_restart == "1.1.2-encoding2", \
    f"pending_restart={w.pending_restart!r}"
print("pending_restart == '1.1.2-encoding2' - the live 1.1.1 "
      "process will restart itself into 1.1.2")
print("SCRATCH VERIFY PASSED")
