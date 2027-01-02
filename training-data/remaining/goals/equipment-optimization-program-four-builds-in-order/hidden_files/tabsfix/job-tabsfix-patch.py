import shutil, subprocess, sys, os, hashlib, datetime, json

SRC = "~/joe-link/joe-link-linux.py"
JL = "~/joe-link"
ts = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
BAK = SRC + ".bak-" + ts + "-opt-grab-hiptensor-tabs"
NOW = datetime.datetime.now().isoformat(timespec="seconds")

def hashes():
    out = {}
    import glob
    for p in sorted(glob.glob(JL + "/opt-*-phases.json")):
        out[os.path.basename(p)] = hashlib.sha256(open(p, "rb").read()).hexdigest()[:16]
    return out

BEFORE = hashes()
print("PHASE_HASHES_BEFORE", json.dumps(BEFORE))

# ---------- 1: write the two new phases files ----------
# Contents are the verbatim seeded step lists (hidden_files/grab-phases.json and
# hidden_files/hiptensor-phases.json, seeded from the series records) -- written as-is.
GRAB_TEXT = '{"headline":"OpenUncensored Qwen4-35B-A3B Q4_K_M — security test before any load: provenance, sha256, chat-template diff vs stock, EOF inspection, per-tensor diff vs the merged stock shards. No load without a clean static pass + Cory\'s go. Record: record-model-grab-qwen4-uncensored.md.","items":[{"name":"Recon: repo and target file identity verified on Hugging Face (HEAD, size, no executables in repo)","note":"Repo OpenUncensored/Qwen4-35B-A3B-Uncensored-GGUF @ 81a0b3d8; target Q4_K_M = 36,007,915,296 B; GGUFs + README only","state":"done"},{"name":"Download: 8 parallel range-chunk parts to NVMe staging (out-of-queue background transfer)","note":"All 8 parts at exact expected sizes; 36,007,915,296 B total (100.00%)","state":"done"},{"name":"Assembly: parts concatenated in order to the final staging file","note":"Final size = 36,007,915,296 B — exact match (job opt-grab-08-assemble)","state":"done"},{"name":"Full-file sha256 + Hugging Face ETag cross-check","note":"DONE — suspect sha256 15de1f950864ffa55ab2dcfe1da06addb69cff87e83538afed2165024d329e05 = HF ETag EXACT MATCH; file is byte-identical to what HF serves","state":"done"},{"name":"Static checks: GGUF metadata + chat-template line-by-line diff vs the stock GGUF (any extra instruction line fails the model outright)","note":"DONE — template NOT identical to the stock UD build\'s: 227 vs 220 lines, 21 diff lines, ALL inside the think/reasoning rendering block (suspect template emits <think> up front and supports an \'effort\' variable; a newer template generation). No instruction-like or hidden lines anywhere in the diff. Metadata differs as expected for a different quantizer (imatrix fields, name/tags) plus the suspect carries no split/MTP-embedded keys (its MTP tensors ship as a separate mtp-*.gguf in the repo)","state":"done"},{"name":"EOF structure check: expected end from tensor offsets+sizes vs actual file size (appended-payload hunt)","note":"DONE — PASS: tensor data ends exactly at EOF (max offset+size = 36,007,915,296 = file size); 0 trailing bytes; no appended payload","state":"done"},{"name":"Per-tensor sha256 diff vs the merged stock shards — the \'only 78 tensors changed, layers 8-33\' claim checked","note":"The long pole: ~70 GB hashed across both files; running now","state":"running"},{"name":"Sandboxed load test (network watch + refusal spot-check + capability sanity vs stock) — ONLY if static passes clean AND Cory says go","note":"Not run. Q-tip stays down; nothing copied live","state":"pending"},{"name":"Final verdict written to the record and reported to Cory","note":"Pending the checks above","state":"pending"}],"updated":"2026-12-14T18:10:00"}'
HT_TEXT = '{"headline": "hipTensor diagnosis \\u2014 why the sweep\'s worst cell load-fails on all three chips (gfx1010 / gfx1201 / gfx1036) and why the from-source build dies in the CK headers. Diagnosis only; no fix build in this pass. Record: record-hiptensor-diagnosis.md.", "items": [{"name": "Load failure reproduced per device: minimal dlopen caller, card name-asserted on each chip, exact error text captured", "note": "All 3 chips: \'Cannot proceed: unsupported host device detected. Exiting.\' rc=1 during dlopen, before any API call (job opt-htdiag-03-load)", "state": "done"}, {"name": "Emitter attribution: which library in the dependency chain prints the exit message", "note": "libhiptensor itself: string exists ONLY in libhiptensor among /opt/rocm/lib/*.so; its NEEDED deps are just libamdhip64/libstdc++/libm/libgcc_s/libc (no CK .so \\u2014 CK is headers+static archives); libamdhip64 alone dlopens clean (job opt-htdiag-01/03)", "state": "done"}, {"name": "Shipped library contents: roc-obj-ls + strings arch inventory of libhiptensor.so.0.1.70204", "note": "roc-obj-ls enumerates no code objects; strings: gfx1010=0, gfx1036=0, gfx1201=1, gfx90a=41 \\u2014 no gfx1010/gfx1036 content at all (job opt-htdiag-01-inventory)", "state": "done"}, {"name": "Source route recon: hipTensor source in pinned tree, its named targets, CK dependency and CK\'s arch lists", "note": "projects/hiptensor @ a834f960; its DEFAULT_GPU_TARGETS = gfx90a/gfx942/gfx950 (xnack+) only; find_package(composable_kernel 1.0.0) -> installed CK 1.2.0 headers; CK default targets list gfx1201 but NOT gfx1010/gfx1036 (jobs opt-htdiag-02/05)", "state": "done"}, {"name": "Source-build failure reproduced: first verbatim error, failing TU, and which CK it compiles against", "note": "Root cause pinned: installed CK 1.2.0 ck.hpp lines 79-87 define CK_BUFFER_RESOURCE_3RD_DWORD only for host/__gfx9__/__gfx103__/__gfx11__/__gfx12__ passes; gfx1010 pass predefines only __gfx1010__ - no branch matches (opt-htdiag-07). Per-arch probe (opt-htdiag-08): common_header.hpp compiles CLEAN for gfx1036, gfx1201, gfx942 and fails ONLY for gfx1010 - the 3-arch build died solely because gfx1010 was in GPU_TARGETS", "state": "done"}, {"name": "Per-chip verdicts + recommended fix routes written to record-hiptensor-diagnosis.md", "note": "record-hiptensor-diagnosis.md written. gfx1201: buildable-from-source candidate (next: GPU_TARGETS=gfx1201-only side build + dlopen probe + grade; hours-scale, unproven past this header). gfx1036: same candidate, weaker (header pass compiles; CK default targets omit it). gfx1010: blocked-with-reason at the CK layer (no macro branch, no CK target, MFMA/XDL instances on RDNA1); only credible route is a shim over hipBLASLt. Load failure is separate: shipped lib exits inside dlopen from its own initializer on ALL chips, contains zero gfx1010/gfx1036 strings, gfx90a=41", "state": "done"}], "updated": "2026-12-14T17:57:04"}'
for fname, txt in [("opt-grab-phases.json", GRAB_TEXT), ("opt-hiptensor-phases.json", HT_TEXT)]:
    p = os.path.join(JL, fname)
    parsed = json.loads(txt)
    if os.path.exists(p):
        prev = json.load(open(p))
        assert len(prev.get("items", [])) == len(parsed["items"]), "existing phases file differs: " + p
        print("EXISTS_OK (idempotent)", p)
        continue
    assert parsed.get("items"), "no items in " + fname
    with open(p, "w") as f:
        f.write(txt if txt.endswith("\n") else txt + "\n")
    print("WROTE", p, os.path.getsize(p), "items:", len(parsed["items"]))

# ---------- 2: patch the page source ----------
src = open(SRC).read()
print("SRC_LEN", len(src))
shutil.copy2(SRC, BAK)
print("BACKUP", BAK)

def rep(old, new, count=1):
    global src
    n = src.count(old)
    assert n == count, f"anchor count {n} != {count} for: {old[:90]!r}"
    src = src.replace(old, new)

# 2a: server whitelist for /opt/<key>
rep('    if key not in ("plan", "llama", "hollow", "trunkmix", "lib9070", "sweep", "power"):',
    '    if key not in ("plan", "llama", "hollow", "trunkmix", "lib9070", "sweep", "power", "grab", "hiptensor"):')

# 2b: runs tag for hiptensor (its jobs are named opt-htdiag-*)
rep('    tag = "opt-" if key == "plan" else "opt-" + key',
    '    tag = "opt-" if key == "plan" else "opt-" + key\n    if key == "hiptensor": tag = "opt-htdiag"  # the diagnosis jobs are named opt-htdiag-*')

# 2c: tab bar buttons (insert before JOBS)
rep('<button class="tab" id="tabOptPower">POWER PROFILE</button><button class="tab" id="tabJobs">JOBS</button>',
    '<button class="tab" id="tabOptPower">POWER PROFILE</button><button class="tab" id="tabOptGrab">MODEL GRAB</button><button class="tab" id="tabOptHiptensor">HIPTENSOR</button><button class="tab" id="tabJobs">JOBS</button>')

# 2d: page divs (insert after the POWER PROFILE page div)
rep('<div id="pageOptPower" style="display:none"><div id="opt-power">loading…</div></div>',
    '<div id="pageOptPower" style="display:none"><div id="opt-power">loading…</div></div>' + chr(10) + '<div id="pageOptGrab" style="display:none"><div id="opt-grab">loading…</div></div>' + chr(10) + '<div id="pageOptHiptensor" style="display:none"><div id="opt-hiptensor">loading…</div></div>')

# 2e: show() display toggles
rep("document.getElementById('pageOptPower').style.display=t=='optpower'?'block':'none';",
    "document.getElementById('pageOptPower').style.display=t=='optpower'?'block':'none';\ndocument.getElementById('pageOptGrab').style.display=t=='optgrab'?'block':'none';\ndocument.getElementById('pageOptHiptensor').style.display=t=='opthiptensor'?'block':'none';")

# 2f: show() tab class lines
rep("document.getElementById('tabOptPower').className='tab'+(t=='optpower'?' on':'');",
    "document.getElementById('tabOptPower').className='tab'+(t=='optpower'?' on':'');\ndocument.getElementById('tabOptGrab').className='tab'+(t=='optgrab'?' on':'');\ndocument.getElementById('tabOptHiptensor').className='tab'+(t=='opthiptensor'?' on':'');")

# 2g: onclick wiring
rep("document.getElementById('tabOptPower').onclick=()=>show('optpower');",
    "document.getElementById('tabOptPower').onclick=()=>show('optpower');\ndocument.getElementById('tabOptGrab').onclick=()=>show('optgrab');\ndocument.getElementById('tabOptHiptensor').onclick=()=>show('opthiptensor');")

# 2h: OPTKEYS + OPTLABELS
rep("const OPTKEYS=['plan','llama','hollow','trunkmix','lib9070','sweep','power'];",
    "const OPTKEYS=['plan','llama','hollow','trunkmix','lib9070','sweep','power','grab','hiptensor'];")
rep("sweep:'STACK SWEEP',power:'POWER PROFILE'};",
    "sweep:'STACK SWEEP',power:'POWER PROFILE',grab:'MODEL GRAB',hiptensor:'HIPTENSOR'};")

open(SRC, "w").write(src)
print("NEW_SRC_LEN", len(src))
r = subprocess.run([sys.executable, "-m", "py_compile", SRC], capture_output=True, text=True)
print("PY_COMPILE_RC", r.returncode, r.stdout, r.stderr)
assert r.returncode == 0
for needle in ["tabOptGrab", "tabOptHiptensor", "pageOptGrab", "pageOptHiptensor", "opt-grab", "opt-hiptensor",
               "'grab','hiptensor'", '"grab", "hiptensor"', 'tag = "opt-htdiag"', "MODEL GRAB", "HIPTENSOR"]:
    print("HAS", needle, src.count(needle))
    assert src.count(needle) >= 1, needle

AFTER = hashes()
for name, h in BEFORE.items():
    assert AFTER.get(name) == h, "pre-existing phases file changed: " + name
print("PREEXISTING_PHASES_UNCHANGED", len(BEFORE))
print("PHASE_HASHES_AFTER", json.dumps(AFTER))

# ---------- 3: detached restart waiter (idle gap only) ----------
WAITER = r'''
import time, json, urllib.request, subprocess, datetime
LOG = "~/joe-link/restart-waiter.log"
def log(m):
    with open(LOG, "a") as f: f.write(datetime.datetime.now().isoformat() + " " + m + "\n")
log("waiter started (MODEL GRAB + HIPTENSOR tabs)")
time.sleep(15)
deadline = time.time() + 6000
quiet = 0
while time.time() < deadline:
    try:
        d = json.load(urllib.request.urlopen("http://127.0.0.1:8799/ping", timeout=10))
        busy = d.get("current_job")
    except Exception as e:
        busy = "unknown:" + str(e)
    if busy is None:
        quiet += 1
        log(f"idle check {quiet}/4")
        if quiet >= 4:
            log("confirmed idle gap (20s quiet) -> restarting joe-link.service")
            r = subprocess.run(["systemctl", "--user", "restart", "joe-link.service"], capture_output=True, text=True)
            log(f"restart rc={r.returncode} out={r.stdout} err={r.stderr}")
            time.sleep(3)
            try:
                d = json.load(urllib.request.urlopen("http://127.0.0.1:8799/ping", timeout=10))
                log(f"post-restart ping: {d}")
            except Exception as e:
                log(f"post-restart ping FAILED: {e}")
            break
    else:
        if quiet: log(f"busy again ({busy}); quiet counter reset")
        quiet = 0
    time.sleep(5)
else:
    log("ABORT: no idle gap within 100 min; service NOT restarted")
log("waiter done")
'''
wp = "~/joe-link/restart-waiter.py"
open(wp, "w").write(WAITER)
subprocess.Popen(["/usr/bin/nohup", sys.executable, wp], stdout=open("~/joe-link/restart-waiter.out", "ab"), stderr=subprocess.STDOUT, start_new_session=True, cwd="~/joe-link")
print("WAITER_LAUNCHED", wp)
print("[done] tabsfix-patch")
import time; print("PATCH_CAPTURE_HOLD", flush=True); time.sleep(25)
