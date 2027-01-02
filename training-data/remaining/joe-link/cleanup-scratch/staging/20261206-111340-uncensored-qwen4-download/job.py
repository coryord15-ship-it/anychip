# Download AtomicChat Qwen4-35B-A3B-Uncensored-GGUF (Q4_K_M + mmproj F16)
# from Hugging Face directly into the LM Studio models folder on Cory's PC.
# Resumable: re-running continues partial files via curl -C -.
# Single file owns the whole verdict: prints per-file status and a final
# RESULTS_JSON line; also writes results.json into the job folder (cwd).
# Any failure becomes a FAILED entry - the verdict is always emitted.

import json
import os
import shutil
import subprocess
import sys
import time

REPO = "AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF"
BASE = "https://huggingface.co/" + REPO + "/resolve/main/"
FILES = [
    "Qwen4-35B-A3B-Uncensored-AD-Q4_K_M.gguf",
    "mmproj-Qwen4-35B-A3B-F16.gguf",
]
MIN_FREE_BYTES = 45 * 1000 * 1000 * 1000
MAX_RESUME_TRIES = 8
STALL_SECONDS = 180          # kill an attempt if no bytes land for this long
SOFT_DEADLINE = 6500         # stop starting new attempts after this many seconds
START = time.time()


def log(msg):
    print(msg, flush=True)


def emit(results):
    log("RESULTS_JSON " + json.dumps(results))
    try:
        with open("results.json", "w") as f:
            json.dump(results, f, indent=2)
    except OSError:
        pass


def curl_bin():
    for name in ("curl.exe", "curl"):
        p = shutil.which(name)
        if p:
            return p
    return None


def expected_size(curl, url):
    # Range probe: ask for byte 0 only, read total from Content-Range.
    # Returns None on any failure (caller turns that into a FAILED entry).
    try:
        out = subprocess.run(
            [curl, "-s", "-L", "-r", "0-0", "-o", os.devnull, "-D", "-", url],
            capture_output=True, text=True, timeout=120,
        )
    except Exception as e:
        log("PROBE ERROR %s: %s" % (url, e))
        return None
    total = None
    for line in out.stdout.splitlines():
        low = line.strip().lower()
        if low.startswith("content-range:"):
            # bytes 0-0/38600000000
            try:
                total = int(low.rsplit("/", 1)[1])
            except Exception:
                pass
    return total


def local_size(path):
    try:
        return os.path.getsize(path)
    except OSError:
        return 0


def download_one(curl, dest_dir, fname):
    url = BASE + fname
    dest = os.path.join(dest_dir, fname)
    exp = expected_size(curl, url)
    if exp is None:
        return {"file": fname, "status": "FAILED", "reason": "could not read expected size from server"}
    have = local_size(dest)
    log("FILE %s expected %.2f GB, have %.2f GB" % (fname, exp / 1e9, have / 1e9))
    if have == exp:
        return {"file": fname, "status": "ALREADY_COMPLETE", "bytes": exp}
    if have > exp:
        return {"file": fname, "status": "FAILED", "reason": "local file larger than expected (%d > %d)" % (have, exp)}

    for attempt in range(1, MAX_RESUME_TRIES + 1):
        have = local_size(dest)
        if have == exp:
            break
        if time.time() - START > SOFT_DEADLINE:
            log("SOFT DEADLINE reached, stopping attempts for %s" % fname)
            break
        log("DOWNLOAD %s attempt %d, resuming at %.2f GB / %.2f GB" % (fname, attempt, have / 1e9, exp / 1e9))
        try:
            proc = subprocess.Popen(
                [curl, "-L", "-C", "-", "--retry", "3", "--retry-delay", "10",
                 "--speed-limit", "102400", "--speed-time", "120",
                 "-o", dest, url],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
        except Exception as e:
            return {"file": fname, "status": "FAILED", "reason": "curl failed to start: %s" % e}
        last_print = 0.0
        last_size = local_size(dest)
        last_growth = time.time()
        overshoot = False
        while proc.poll() is None:
            now = time.time()
            cur = local_size(dest)
            if cur > last_size:
                last_size = cur
                last_growth = now
            kill_reason = None
            if cur > exp:
                overshoot = True
                kill_reason = "local file grew past expected size (%d > %d)" % (cur, exp)
            if now - last_growth > STALL_SECONDS:
                kill_reason = "stall: no growth for %ds" % STALL_SECONDS
            elif now - START > SOFT_DEADLINE:
                kill_reason = "soft deadline reached"
            if kill_reason:
                log("KILLING attempt on %s (%s)" % (fname, kill_reason))
                try:
                    proc.kill()
                except Exception:
                    pass
                break
            if now - last_print >= 60:
                last_print = now
                pct = (100.0 * cur / exp) if exp else 0.0
                log("PROGRESS %s %.2f / %.2f GB (%.1f%%)" % (fname, cur / 1e9, exp / 1e9, pct))
            time.sleep(5)
        # Confirm the curl process is really gone before any next attempt
        # writes to the same file; if it will not die, fail the file here
        # rather than risk two writers on one dest.
        alive = proc.poll() is None
        if alive:
            try:
                proc.wait(timeout=30)
                alive = False
            except Exception:
                alive = proc.poll() is None
        if alive:
            try:
                proc.kill()
                proc.wait(timeout=15)
                alive = proc.poll() is None
            except Exception:
                alive = proc.poll() is None
        if alive:
            return {"file": fname, "status": "FAILED",
                    "reason": "curl process would not exit; refusing to start a second writer on the same file"}
        if overshoot:
            return {"file": fname, "status": "FAILED",
                    "reason": "local file grew past expected size (expected %d)" % exp}
        have = local_size(dest)
        log("ATTEMPT %d ended rc=%s, have %.2f GB" % (attempt, proc.returncode, have / 1e9))
        if have == exp:
            break
        time.sleep(10)

    have = local_size(dest)
    if have == exp:
        return {"file": fname, "status": "DOWNLOADED", "bytes": exp}
    return {"file": fname, "status": "FAILED",
            "reason": "size mismatch after retries: have %d, expected %d" % (have, exp)}


def main():
    results = {"repo": REPO, "files": [], "verdict": "FAILED"}
    try:
        curl = curl_bin()
        if not curl:
            results["error"] = "curl not found on this PC"
            return 1

        home = os.path.expanduser("~")
        dest_dir = os.path.join(home, ".lmstudio", "models", "AtomicChat", "Qwen4-35B-A3B-Uncensored-GGUF")
        os.makedirs(dest_dir, exist_ok=True)
        log("DEST " + dest_dir)

        free = shutil.disk_usage(dest_dir).free
        log("FREE SPACE %.1f GB" % (free / 1e9))
        if free < MIN_FREE_BYTES:
            results["error"] = "not enough free space: %.1f GB free, need at least 45 GB" % (free / 1e9)
            return 1

        ok = True
        for fname in FILES:
            try:
                r = download_one(curl, dest_dir, fname)
            except Exception as e:
                r = {"file": fname, "status": "FAILED", "reason": "unexpected error: %s" % e}
            results["files"].append(r)
            log("FILE_DONE " + json.dumps(r))
            if r["status"] not in ("DOWNLOADED", "ALREADY_COMPLETE"):
                ok = False

        results["verdict"] = "OK" if ok else "FAILED"
        return 0 if ok else 1
    except Exception as e:
        results["error"] = "unexpected error: %s" % e
        return 1
    finally:
        emit(results)


if __name__ == "__main__":
    sys.exit(main())
