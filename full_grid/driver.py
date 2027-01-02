#!/usr/bin/env python3
"""AnyChip full-grid run driver (Joe, Jan 2, 2027).

Runs the lanes in full_grid/queue.json one at a time on this rig, in order,
fail-soft: a lane that crashes is marked failed with its exit code and the
driver moves on. State lands in full_grid/state.json after every lane and
heartbeats every 30 s while a lane runs, so a watcher can always tell
running from stalled. A lane reports its result count by printing a final
line of the form:  CELLS <n>
Re-running the driver resumes: lanes already done are skipped.
"""
import json, os, subprocess, sys, threading, time  # noqa: F401  (threading used by save())

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FG = os.path.join(ROOT, "full_grid")
STATE = os.path.join(FG, "state.json")
QUEUE = os.path.join(FG, "queue.json")
LOGS = os.path.join(FG, "logs")
os.makedirs(LOGS, exist_ok=True)


def now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def load(path, default):
    try:
        with open(path) as f:
            return json.load(f)
    except Exception:
        return default


_save_lock = threading.Lock()


def save(state):
    with _save_lock:
        tmp = f"{STATE}.{os.getpid()}.{threading.get_ident()}.tmp"
        with open(tmp, "w") as f:
            json.dump(state, f, indent=1)
        os.replace(tmp, STATE)


def main():
    queue = load(QUEUE, {"lanes": []})
    state = load(STATE, {"run_started": now(), "lanes": {}, "cells_done": 0})
    state.setdefault("lanes", {})
    stop_beat = threading.Event()

    def beat():
        while not stop_beat.is_set():
            state["heartbeat"] = now()
            save(state)
            stop_beat.wait(30)

    threading.Thread(target=beat, daemon=True).start()

    for lane in queue["lanes"]:
        lid = lane["id"]
        prev = state["lanes"].get(lid, {})
        if prev.get("status") == "done":
            continue
        state["lanes"][lid] = {"status": "running", "title": lane["title"],
                               "started": now()}
        save(state)
        log_path = os.path.join(LOGS, lid + ".log")
        t0 = time.time()
        cells = None
        with open(log_path, "a") as log:
            log.write(f"\n=== {lid} start {now()} ===\n")
            log.flush()
            p = subprocess.Popen(lane["cmd"], shell=True, cwd=ROOT,
                                 stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                 text=True, bufsize=1)
            for line in p.stdout:
                log.write(line)
                log.flush()
                s = line.strip()
                if s.startswith("CELLS "):
                    try:
                        cells = int(s.split()[1])
                    except Exception:
                        pass
            p.wait()
        secs = round(time.time() - t0, 1)
        st = state["lanes"][lid]
        st.update({"status": "done" if p.returncode == 0 else "failed",
                   "rc": p.returncode, "seconds": secs, "cells": cells,
                   "finished": now()})
        if cells:
            state["cells_done"] = sum(
                (v.get("cells") or 0) for v in state["lanes"].values()
                if v.get("status") == "done")
        save(state)
        print(f"[{now()}] {lid}: {st['status']} rc={p.returncode} "
              f"{secs}s cells={cells}", flush=True)

    state["queue_drained"] = now()
    save(state)
    stop_beat.set()
    print("queue drained", flush=True)


if __name__ == "__main__":
    main()
