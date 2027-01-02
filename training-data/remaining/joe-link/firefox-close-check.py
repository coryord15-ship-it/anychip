import json
import subprocess
import time


def ps(script, timeout=60):
    r = subprocess.run(
        ["powershell", "-NoProfile", "-NonInteractive", "-Command", script],
        capture_output=True, text=True, timeout=timeout)
    return r.stdout.strip(), r.stderr.strip()


def list_firefox():
    out, _ = ps(
        "$p = Get-Process firefox -ErrorAction SilentlyContinue | "
        "Select-Object Id, StartTime; "
        "if ($p) { $p | ConvertTo-Json -Compress }")
    if not out:
        return []
    data = json.loads(out)
    if isinstance(data, dict):
        data = [data]
    result = []
    for item in data:
        st = item.get("StartTime")
        # PowerShell serializes DateTime as /Date(ms)/ in older hosts or
        # ISO string in newer ones; normalize to a readable local string.
        if isinstance(st, str) and st.startswith("/Date("):
            ms = int(st[6:st.index(")")].split("+")[0].split("-")[0])
            st = time.strftime("%Y-%m-%d %H:%M:%S",
                               time.localtime(ms / 1000.0))
        result.append({"pid": item.get("Id"), "start_time": st})
    return result


def main():
    before = list_firefox()
    print("BEFORE_COUNT:", len(before))
    for p in before:
        print("PID:", p["pid"], "StartTime:", p["start_time"])

    if before:
        # Graceful close first.
        ps("Get-Process firefox -ErrorAction SilentlyContinue | "
           "ForEach-Object { $_.CloseMainWindow() | Out-Null }")
        time.sleep(4)
        mid = list_firefox()
        print("AFTER_GRACEFUL_COUNT:", len(mid))
        if mid:
            subprocess.run(["taskkill", "/F", "/IM", "firefox.exe"],
                           capture_output=True, text=True, timeout=60)
            time.sleep(2)

    time.sleep(3)
    after = list_firefox()
    print("FINAL_COUNT:", len(after))
    for p in after:
        print("REMAINING PID:", p["pid"], "StartTime:", p["start_time"])


main()
