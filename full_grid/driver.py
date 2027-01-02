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
import json, os, shlex, subprocess, sys, threading, time  # noqa: F401  (threading used by save())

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


IDLE_EXIT_SECS = 12 * 3600  # exit after 12 h with an empty queue
IDLE_POLL_SECS = 60


def main():
    state = load(STATE, {"run_started": now(), "lanes": {}, "cells_done": 0})
    state.setdefault("lanes", {})
    stop_beat = threading.Event()
    attempted = set()  # lanes this process has run; failed ones retry only on a fresh driver start

    def beat():
        while not stop_beat.is_set():
            state["heartbeat"] = now()
            save(state)
            stop_beat.wait(30)

    threading.Thread(target=beat, daemon=True).start()

    idle_since = None
    while True:
        queue = load(QUEUE, {"lanes": []})
        pending = []
        for lane in queue["lanes"]:
            lid = lane["id"]
            if lid in attempted:
                continue
            if state["lanes"].get(lid, {}).get("status") == "done":
                continue
            pending.append(lane)
        if not pending:
            # Queue drained: do NOT exit. Mark it, keep heartbeating, and
            # watch queue.json — new lanes start on their own within a
            # minute of being staged. (Cory, Jan 2, 2027: the finish has
            # to start the next thing, not wait for a timer.)
            if state.get("queue_drained") is None:
                state["queue_drained"] = now()
                save(state)
                print(f"[{now()}] queue drained — idling, watching for new lanes", flush=True)
            if idle_since is None:
                idle_since = time.time()
            if time.time() - idle_since > IDLE_EXIT_SECS:
                print(f"[{now()}] idle {IDLE_EXIT_SECS}s — exiting", flush=True)
                break
            time.sleep(IDLE_POLL_SECS)
            continue
        idle_since = None
        state.pop("queue_drained", None)
        lane = pending[0]
        lid = lane["id"]
        attempted.add(lid)
        state["lanes"][lid] = {"status": "running", "title": lane["title"],
                               "started": now()}
        save(state)
        log_path = os.path.join(LOGS, lid + ".log")
        t0 = time.time()
        cells = None
        with open(log_path, "a") as log:
            log.write(f"\n=== {lid} start {now()} ===\n")
            log.flush()
            p = subprocess.Popen([os.path.expanduser(t) for t in shlex.split(lane["cmd"])], cwd=ROOT,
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

    stop_beat.set()
    print("driver exiting", flush=True)


if __name__ == "__main__":
    main()
