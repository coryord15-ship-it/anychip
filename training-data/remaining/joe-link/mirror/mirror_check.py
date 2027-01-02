#!/usr/bin/env python3
# mirror_check.py -- Joe Link notice-board state check (Joe's VM).
#
# Pings the PC agent, collects Joe-side (VM) stats, compares against the
# last recorded state, writes state.json + board.html beside this file,
# and prints a one-line JSON verdict for the caller (cron / Joe):
#   {"pc_state": "up"|"down", "current_job": <id|null>,
#    "transition": "none"|"pc_down"|"pc_up"|"job_finished_ok"|
#                  "job_finished_bad"|"job_changed",
#    "job_state": <agent job state or null>, "checked_at": "..."}
#
# Pure stdlib. No secrets. Safe to run any time.

import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
JOE_LINK = os.path.expanduser("~/workspace/joe-link/joe_link.py")
STATE = os.path.join(HERE, "state.json")
BOARD = os.path.join(HERE, "board.html")


def vm_stats():
    load1 = float(open("/proc/loadavg").read().split()[0])
    mem = {}
    for line in open("/proc/meminfo"):
        k, _, rest = line.partition(":")
        if k in ("MemTotal", "MemAvailable"):
            mem[k] = int(rest.split()[0])  # kB
    total_mb = mem.get("MemTotal", 0) // 1024
    avail_mb = mem.get("MemAvailable", 0) // 1024
    used_pct = round(100.0 * (total_mb - avail_mb) / total_mb) if total_mb else 0
    st = os.statvfs("/")
    disk_free_gb = round(st.f_bavail * st.f_frsize / 1e9, 1)
    up_s = int(float(open("/proc/uptime").read().split()[0]))
    return {
        "load1": load1,
        "mem_used_pct": used_pct,
        "mem_avail_mb": avail_mb,
        "disk_free_gb": disk_free_gb,
        "uptime_min": up_s // 60,
    }


def ping_agent():
    t0 = time.time()
    try:
        out = subprocess.run(
            [sys.executable, JOE_LINK, "ping"],
            capture_output=True, text=True, timeout=45)
        latency = int((time.time() - t0) * 1000)
        if out.returncode != 0:
            return None, latency
        return json.loads(out.stdout), latency
    except Exception:
        return None, int((time.time() - t0) * 1000)


def job_status(job_id):
    try:
        out = subprocess.run(
            [sys.executable, JOE_LINK, "status", job_id],
            capture_output=True, text=True, timeout=45)
        if out.returncode != 0:
            return None
        return json.loads(out.stdout)
    except Exception:
        return None


def short_name(job_id):
    if not job_id:
        return ""
    parts = job_id.split("-", 2)
    if len(parts) == 3 and parts[0].isdigit() and parts[1].isdigit():
        return parts[2]
    return job_id


def esc(s):
    return (str(s).replace("&", "&amp;").replace("<", "&lt;")
            .replace(">", "&gt;"))


def render(snap):
    pc = snap["pc"]
    vm = snap["vm"]
    if pc["state"] == "down" and pc.get("down_confirmed"):
        head_bg, head_fg = "#7a1020", "#ffffff"
        head = "PC DOWN since " + esc(snap["pc_since_h"])
        sub = "Last seen " + esc(snap.get("last_seen_h", "?"))
    elif pc["state"] == "down":
        head_bg, head_fg = "#7a5b10", "#ffffff"
        head = "PC NOT ANSWERING - confirming"
        sub = "One missed check is a blink, not an outage - checking again"
    elif pc.get("current_job"):
        head_bg, head_fg = "#0d4d8f", "#ffffff"
        head = "RUNNING - " + esc(short_name(pc["current_job"]))
        sub = "Job started " + esc(pc.get("job_since_h", ""))
    else:
        head_bg, head_fg = "#0d6e2e", "#ffffff"
        head = "ALL GOOD - idle"
        sub = "PC is up, nothing running"
    rows = []
    if pc["state"] == "up":
        rows.append(("PC agent", "joe-link v" + esc(pc.get("version", "?")) +
                     " - answered in " + str(pc.get("latency_ms", "?")) + " ms"))
        rows.append(("PC time", esc(pc.get("time", ""))))
        ram = pc.get("ram") or {}
        if ram:
            rows.append(("PC RAM", "%s GB free of %s GB (%s%% loaded)" % (
                ram.get("avail_gb"), ram.get("total_gb"),
                ram.get("load_pct"))))
        if pc.get("current_job"):
            rows.append(("Current job", esc(pc["current_job"])))
            if pc.get("job_state"):
                rows.append(("Job state", esc(pc["job_state"])))
            tail = pc.get("output_tail") or ""
            lines = [ln for ln in tail.strip().splitlines() if ln.strip()]
            if lines:
                rows.append(("Latest output", esc(lines[-1][:160])))
        else:
            rows.append(("Current job", "none"))
        loaded = [k for k, v in (pc.get("lm_models") or {}).items()
                  if v not in ("not-loaded", "not_loaded", "unloaded")]
        rows.append(("LM Studio", ("loaded: " + ", ".join(loaded))
                     if loaded else "no model loaded"))
    else:
        rows.append(("PC agent", "not answering"))
    rows.append(("--- Joe's side ---", ""))
    rows.append(("Joe VM CPU load", str(vm["load1"])))
    rows.append(("Joe VM memory", "%s%% used (%s MB free)" % (
        vm["mem_used_pct"], vm["mem_avail_mb"])))
    rows.append(("Joe VM disk", "%s GB free" % vm["disk_free_gb"]))
    rows.append(("Joe VM uptime", "%d min" % vm["uptime_min"]))
    body_rows = "\n".join(
        '<div class="row"><span class="k">%s</span><span class="v">%s</span></div>'
        % (esc(k), esc(v)) for k, v in rows)
    return """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Joe Link - Notice Board</title>
<style>
body {{ background:#0b0e13; color:#e8ecf1; font-family: system-ui, sans-serif;
       margin:0; padding:16px; }}
.head {{ background:{bg}; color:{fg}; border-radius:14px; padding:22px 18px;
        font-size:30px; font-weight:800; line-height:1.2; }}
.sub {{ font-size:19px; font-weight:600; margin-top:6px; opacity:.9; }}
.stamp {{ color:#9fb0c3; font-size:15px; margin:14px 2px; line-height:1.45; }}
.row {{ display:flex; justify-content:space-between; gap:14px;
       border-bottom:1px solid #232a35; padding:11px 2px; font-size:18px; }}
.k {{ color:#9fb0c3; }} .v {{ font-weight:650; text-align:right; }}
.foot {{ color:#9fb0c3; font-size:15px; margin-top:16px; line-height:1.5; }}
a {{ color:#6db3ff; }}
</style></head><body>
<div class="head">{head}<div class="sub">{sub}</div></div>
<div class="stamp">Updated {now} by Joe. This board is checked every few
minutes and rewritten when anything changes - it is a notice board, not
live data. If this stamp is old, Joe's side is the problem.</div>
{rows}
<div class="foot">Full dashboard (served by the PC, big text):
http://<tailscale-ip>:8799/dashboard - needs Tailscale on this phone.</div>
</body></html>""".format(bg=head_bg, fg=head_fg, head=head, sub=sub,
                         now=esc(snap["checked_at_h"]), rows=body_rows)


def main():
    now = time.time()
    now_h = time.strftime("%Y-%m-%d %I:%M:%S %p", time.localtime(now))
    prev = {}
    if os.path.exists(STATE):
        try:
            prev = json.load(open(STATE))
        except Exception:
            prev = {}
    status, latency = ping_agent()
    pc_up = status is not None
    cur_job = status.get("current_job") if pc_up else prev.get("current_job")
    job_state = None
    output_tail = ""
    if pc_up and status.get("current_job"):
        js = job_status(status["current_job"])
        if js:
            job_state = js.get("state")
            output_tail = js.get("output_tail") or ""
    # transitions
    prev_up = prev.get("pc_state") == "up"
    prev_job = prev.get("current_job")
    new_job = status.get("current_job") if pc_up else None
    # Outage confirmation (Cory's rule, born Dec 14, confirmed Dec 28):
    # one failed check through the single pipe is a blink on Joe's side,
    # not an outage. pc_down fires only after 2 consecutive failed checks
    # spanning >= 3 minutes. A streak that ends before confirming raises
    # no pc_up either -- Cory never hears about blinks at all.
    if pc_up:
        down_since, down_checks, down_alerted = None, 0, False
    elif prev_up or prev.get("down_since") is None:
        down_since, down_checks, down_alerted = now, 1, False
    else:
        down_since = prev.get("down_since")
        down_checks = int(prev.get("down_checks") or 0) + 1
        down_alerted = bool(prev.get("down_alerted"))
    transition = "none"
    if prev and not pc_up:
        if (not down_alerted and down_checks >= 2
                and (now - (down_since or now)) >= 180):
            transition = "pc_down"
            down_alerted = True
    elif prev and pc_up and not prev_up:
        if prev.get("down_alerted"):
            transition = "pc_up"
    elif pc_up and prev_up:
        if prev_job and not new_job:
            last = prev.get("last_job_state")
            transition = ("job_finished_bad" if last in (
                "failed", "killed", "dead", "error")
                else "job_finished_ok")
        elif new_job != prev_job:
            transition = "job_changed"
    pc_since = prev.get("pc_since")
    if not prev or (pc_up != prev_up):
        pc_since = now
    job_since = prev.get("job_since")
    if new_job != prev_job:
        job_since = now
    snap = {
        "checked_at": now,
        "checked_at_h": now_h,
        "pc": {
            "state": "up" if pc_up else "down",
            "down_confirmed": bool(down_alerted),
            "version": (status or {}).get("version"),
            "time": (status or {}).get("time"),
            "ram": (status or {}).get("ram"),
            "lm_models": (status or {}).get("lm_models"),
            "current_job": new_job if pc_up else None,
            "job_state": job_state,
            "output_tail": output_tail,
            "latency_ms": latency,
            "job_since_h": time.strftime(
                "%I:%M %p", time.localtime(job_since)) if job_since else "",
        },
        "pc_since": pc_since,
        "pc_since_h": time.strftime("%I:%M %p", time.localtime(pc_since))
        if pc_since else "",
        "last_seen_h": prev.get("last_seen_h") if not pc_up else now_h,
        "vm": vm_stats(),
    }
    state_out = {
        "pc_state": snap["pc"]["state"],
        "current_job": new_job if pc_up else prev_job,
        "last_job_state": job_state or prev.get("last_job_state"),
        "pc_since": pc_since,
        "job_since": job_since,
        "last_seen_h": now_h if pc_up else prev.get("last_seen_h"),
        "last_check": now,
        "down_since": down_since,
        "down_checks": down_checks,
        "down_alerted": down_alerted,
    }
    with open(STATE, "w") as f:
        json.dump(state_out, f, indent=1)
    with open(BOARD, "w") as f:
        f.write(render(snap))
    # Structured snapshot for the notice-board Space action.
    if pc_up:
        if new_job:
            s_head, s_tone = "RUNNING - " + short_name(new_job), "blue"
        else:
            s_head, s_tone = "ALL GOOD - idle", "green"
    elif down_alerted:
        s_head, s_tone = "PC DOWN since " + snap["pc_since_h"], "red"
    else:
        s_head = "PC NOT ANSWERING - confirming"
        s_tone = "yellow"
    s_rows = []
    if pc_up:
        s_rows.append(["PC agent", "joe-link v%s - answered in %s ms" % (
            snap["pc"].get("version"), snap["pc"].get("latency_ms"))])
        ram = snap["pc"].get("ram") or {}
        if ram:
            s_rows.append(["PC RAM", "%s GB free of %s GB (%s%% loaded)" % (
                ram.get("avail_gb"), ram.get("total_gb"),
                ram.get("load_pct"))])
        if new_job:
            s_rows.append(["Current job", str(new_job)])
            if job_state:
                s_rows.append(["Job state", str(job_state)])
            tail = [ln for ln in (output_tail or "").strip().splitlines()
                    if ln.strip()]
            if tail:
                s_rows.append(["Latest output", tail[-1][:160]])
        else:
            s_rows.append(["Current job", "none"])
        loaded = [k for k, v in (snap["pc"].get("lm_models") or {}).items()
                  if v not in ("not-loaded", "not_loaded", "unloaded")]
        s_rows.append(["LM Studio", ("loaded: " + ", ".join(loaded))
                       if loaded else "no model loaded"])
    else:
        s_rows.append(["PC agent", "not answering"])
        s_rows.append(["Last seen", str(snap.get("last_seen_h", "?"))])
    vm = snap["vm"]
    s_rows.append(["Joe VM CPU load", str(vm["load1"])])
    s_rows.append(["Joe VM memory", "%s%% used (%s MB free)" % (
        vm["mem_used_pct"], vm["mem_avail_mb"])])
    s_rows.append(["Joe VM disk", "%s GB free" % vm["disk_free_gb"]])
    s_rows.append(["Joe VM uptime", "%d min" % vm["uptime_min"]])
    with open(os.path.join(HERE, "snapshot.json"), "w") as f:
        json.dump({"headline": s_head, "tone": s_tone,
                   "updated": now_h, "rows": s_rows}, f, indent=1)
    print(json.dumps({
        "pc_state": snap["pc"]["state"],
        "current_job": new_job if pc_up else None,
        "transition": transition,
        "job_state": job_state,
        "checked_at": now_h,
    }))


if __name__ == "__main__":
    main()
