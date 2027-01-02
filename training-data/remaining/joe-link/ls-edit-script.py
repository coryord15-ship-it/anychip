import hashlib, os, shutil, subprocess, sys

P = "~/joe-link/joe-link-linux.py"
BAK = P + ".bak-livestrip"
EXPECTED_SHA = "faa1e20774563e04f1660cfc8d892d7e64dabe2b2751eb8fc3bc7533faf39c3d"

src = open(P).read()
sha = hashlib.sha256(src.encode()).hexdigest()
print("FOUND_SHA", sha, "SIZE", len(src))
if sha != EXPECTED_SHA:
    print("ABORT: file changed since it was read; not editing")
    sys.exit(0)
if os.path.exists(BAK):
    print("ABORT: backup .bak-livestrip already exists; not editing")
    sys.exit(0)

HELPERS = r'''def _plain_job_name(job_id):
    # "20261212-210830-20261212-2111-auth-precompute-small-v2" ->
    # "auth-precompute-small-v2": drop the agent's own timestamp
    # prefix (and any timestamp segment the submitter baked into
    # the name), leaving the job's plain name for the strip.
    return re.sub(r"^(\d{8}-\d{4,6}-)+", "", str(job_id or ""))


def _live_now():
    # The agent's OWN truth about this instant: the job it is
    # running right now (module state) and that job's heartbeat
    # lines, read from the job's output.txt -- the same file the
    # Jobs tab LIVE LOG renders, so the strip can never drift from
    # it the way hand-written activity.json entries did. Returns
    # None when no job is running. Heartbeat text is the line
    # content after the "[hb ...]" marker, verbatim.
    jid = _current.get("job_id")
    if not jid:
        return None
    hbs = []
    try:
        p = os.path.join(JOBS_DIR, jid, "output.txt")
        with open(p, "rb") as f:
            f.seek(0, 2)
            size = f.tell()
            f.seek(max(0, size - 262144))
            text = f.read().decode("utf-8", "replace")
        for ln in text.splitlines():
            s = ln.strip()
            if s.startswith("[hb "):
                m = re.match(r"\[hb [^\]]*\]\s*(.*)", s)
                hbs.append(m.group(1).strip() if m else s)
    except Exception:
        hbs = []
    return {"job_id": jid, "name": _plain_job_name(jid),
            "heartbeat": hbs[-1] if hbs else None,
            "heartbeats": list(reversed(hbs[-40:]))}


_DEVICE_TOKENS = (("gfx1201", "gfx1201"), ("9070", "gfx1201"),
                  ("gfx1010", "gfx1010"), ("5700", "gfx1010"),
                  ("gfx1036", "gfx1036"), ("igpu", "gfx1036"),
                  ("cpu", "cpu"))


def _device_from_text(text):
    # A roster device id honestly named in a job name (an exact
    # token), else None. Never guessed from anything weaker.
    toks = re.split(r"[^a-z0-9+]+", str(text or "").lower())
    for tok in toks:
        for needle, did in _DEVICE_TOKENS:
            if tok == needle:
                return did
    return None


def _strip_activity(act, act_dev):
    # The current-work strip's payload, from the most truthful
    # source available, in order:
    # 1. a job is running -> the agent's own job (plain name) as
    #    the headline and its newest heartbeat line as progress;
    #    the device label comes from the job's own name when it
    #    names one, else from activity.json's device (act_dev,
    #    computed by the caller exactly as before).
    # 2. no job running -> activity.json as before (done / idle).
    live = _live_now()
    if live:
        dev = _device_from_text(live["name"]) or act_dev
        return {"state": "running", "device": dev,
                "device_label": _GRID_LABELS.get(dev) if dev else "",
                "working_on": live["name"],
                "progress": live["heartbeat"], "elapsed": None}
    act = act or {}
    astate = str(act.get("state") or "")
    if astate in ("running", "done") and act_dev:
        out = {"state": astate, "device": act_dev,
               "device_label": _GRID_LABELS[act_dev],
               "working_on": str(act.get("working_on") or ""),
               "progress": None, "elapsed": None}
        if astate == "running":
            pv = act.get("progress")
            if isinstance(pv, str) and pv.strip():
                out["progress"] = pv.strip()
            else:
                out["elapsed"] = _grid_elapsed(act.get("started"))
        return out
    return None'''

LT_DEVICES_OLD = """            run_prog = _grid_elapsed(act.get("started"))
    devices = []
    spill = []"""
LT_DEVICES_NEW = """            run_prog = _grid_elapsed(act.get("started"))
    live = _live_now()
    devices = []
    spill = []"""

LT_MATCH_OLD = """            verdict = lt.get("verdict")
            if verdict:
                state = ("authenticated" if verdict == "AUTHENTICATED"
                         else "failed" if verdict == "FAILED" else "other")
            elif (active_id == did and run_tokens and
                  (str(r.get("name") or "").lower() in run_tokens or
                   str(r.get("spec") or "").lower() in run_tokens)):
                state = "running"
            else:
                state = "not_run"
            out_rows.append({"name": r.get("name"), "spec": r.get("spec"),
                             "tf": r.get("tf"), "err": r.get("err"),
                             "route": r.get("route"), "state": state,
                             "verdict": verdict, "note": lt.get("note"),
                             "numbers": _live_numbers(lt),
                             "progress": run_prog if state == "running" else None})"""
LT_MATCH_NEW = """            verdict = lt.get("verdict")
            job_prog = None
            if live:
                # RUNNING from the agent's own truth first: the
                # running job's name, or its heartbeats naming this
                # candidate; the newest such heartbeat is the row's
                # progress. activity.json matching stays below as
                # the fallback for when no job is running.
                nm = str(r.get("name") or "").lower()
                sp = str(r.get("spec") or "").lower()
                for hbtxt in live["heartbeats"]:
                    low = hbtxt.lower()
                    if (nm and nm in low) or (sp and sp in low):
                        job_prog = hbtxt
                        break
                if job_prog is None and ((nm and nm in live["name"].lower())
                                         or (sp and sp in live["name"].lower())):
                    job_prog = live["heartbeat"]
            if verdict:
                state = ("authenticated" if verdict == "AUTHENTICATED"
                         else "failed" if verdict == "FAILED" else "other")
            elif job_prog is not None:
                state = "running"
            elif (active_id == did and run_tokens and
                  (str(r.get("name") or "").lower() in run_tokens or
                   str(r.get("spec") or "").lower() in run_tokens)):
                state = "running"
            else:
                state = "not_run"
            row_prog = job_prog if job_prog is not None else run_prog
            out_rows.append({"name": r.get("name"), "spec": r.get("spec"),
                             "tf": r.get("tf"), "err": r.get("err"),
                             "route": r.get("route"), "state": state,
                             "verdict": verdict, "note": lt.get("note"),
                             "numbers": _live_numbers(lt),
                             "progress": row_prog if state == "running" else None})"""

LT_STRIP_OLD = '''    strip_act = None
    if astate in ("running", "done") and active_id:
        strip_act = {"state": astate, "device": active_id,
                     "device_label": _GRID_LABELS[active_id],
                     "working_on": str(act.get("working_on") or ""),
                     "progress": None, "elapsed": None}
        if astate == "running":
            pv = act.get("progress")
            if isinstance(pv, str) and pv.strip():
                strip_act["progress"] = pv.strip()
            else:
                strip_act["elapsed"] = _grid_elapsed(act.get("started"))
    live_active = active_id if active_id in _LIVE_DEVICES else "gfx1201"'''
LT_STRIP_NEW = """    strip_act = _strip_activity(act, active_id)
    live_active = active_id if active_id in _LIVE_DEVICES else "gfx1201"
    if strip_act and strip_act.get("device") in _LIVE_DEVICES:
        live_active = strip_act["device"]"""

GRID_RET_OLD = """    return {"active": active_id, "devices": devices,
            "activity": strip_act,
            "updated": datetime.now().isoformat()}"""
GRID_RET_NEW = """    strip_act = _strip_activity(act, active_id)
    return {"active": active_id, "devices": devices,
            "activity": strip_act,
            "updated": datetime.now().isoformat()}"""

EM = "—"
JS_OLD = "WORKING ON: '+(A.device_label||'')+' " + EM + " '+(A.working_on||'')+'</div>'"
JS_NEW = "WORKING ON: '+((A.device_label?A.device_label+' " + EM + " ':'')+(A.working_on||''))+'</div>'"

PAIRS = [
    ("def _now_id(name):", HELPERS + "\n\n\ndef _now_id(name):", 1),
    (LT_DEVICES_OLD, LT_DEVICES_NEW, 1),
    (LT_MATCH_OLD, LT_MATCH_NEW, 1),
    (LT_STRIP_OLD, LT_STRIP_NEW, 1),
    (GRID_RET_OLD, GRID_RET_NEW, 1),
    (JS_OLD, JS_NEW, 2),
]

for old, new, want in PAIRS:
    n = src.count(old)
    if n != want:
        print("ABORT: anchor count", n, "want", want, "for", repr(old[:70]))
        sys.exit(0)
    src = src.replace(old, new)

shutil.copy2(P, BAK)
print("BACKUP", BAK, os.path.getsize(BAK))
open(P, "w").write(src)
newsha = hashlib.sha256(src.encode()).hexdigest()
print("WROTE", len(src), "SHA", newsha)
r = subprocess.run(["python3", "-m", "py_compile", P],
                   capture_output=True, text=True)
print("PY_COMPILE rc", r.returncode, (r.stderr or "")[-400:])
if r.returncode != 0:
    shutil.copy2(BAK, P)
    print("RESTORED from backup after compile failure")
    sys.exit(0)

WAITER_SH = """#!/bin/bash
idle=0
for i in $(seq 1 90); do
  cur=$(curl -s --max-time 5 http://127.0.0.1:8799/ping | python3 -c 'import sys,json;print(json.load(sys.stdin).get("current_job"))' 2>/dev/null)
  if [ "$cur" = "None" ]; then idle=$((idle+1)); else idle=0; fi
  if [ "$idle" -ge 2 ]; then
    systemctl --user restart joe-link.service
    echo "restarted $(date)" >> ~/joe-link/livestrip-restart-waiter.log
    exit 0
  fi
  sleep 5
done
echo "gave up $(date)" >> ~/joe-link/livestrip-restart-waiter.log
exit 1
"""
waiter = "~/joe-link/livestrip-restart-waiter.sh"
open(waiter, "w").write(WAITER_SH)
os.chmod(waiter, 0o755)
r = subprocess.run(["systemd-run", "--user", "--unit=livestrip-restart-waiter",
                    "--collect", "/bin/bash", waiter],
                   capture_output=True, text=True)
print("SYSTEMD_RUN rc", r.returncode, ((r.stdout or "") + (r.stderr or ""))[-300:])
r2 = subprocess.run(["systemctl", "--user", "is-active",
                     "livestrip-restart-waiter.service"],
                    capture_output=True, text=True)
print("WAITER_ACTIVE:", (r2.stdout or "").strip())
print("EDIT_DONE")
