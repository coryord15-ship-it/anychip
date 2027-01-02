import subprocess, time

def count():
    r = subprocess.run(['tasklist', '/FI', 'IMAGENAME eq chrome.exe', '/FO', 'CSV', '/NH'],
                       capture_output=True, text=True)
    lines = [l for l in r.stdout.splitlines() if 'chrome.exe' in l.lower()]
    return len(lines)

before = count()
print('BEFORE_COUNT:', before)

# Graceful close: ask Chrome's main window(s) to close via WM_CLOSE
ps = (
    "Get-Process chrome -ErrorAction SilentlyContinue | "
    "Where-Object { $_.MainWindowHandle -ne 0 } | "
    "ForEach-Object { $_.CloseMainWindow() | Out-Null }"
)
subprocess.run(['powershell', '-NoProfile', '-Command', ps], capture_output=True, text=True)
time.sleep(3)

after_grace = count()
print('AFTER_GRACEFUL:', after_grace)

if after_grace > 0:
    subprocess.run(['taskkill', '/F', '/IM', 'chrome.exe'], capture_output=True, text=True)
    time.sleep(2)

final = count()
print('FINAL_COUNT:', final)
print('CLOSED:', before - final)
