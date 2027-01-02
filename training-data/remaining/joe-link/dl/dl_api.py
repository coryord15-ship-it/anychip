import json, subprocess, sys

PROXY = subprocess.run(['bash', '-c', 'echo "${HTTPS_PROXY%:*}:3130"'],
                       capture_output=True, text=True).stdout.strip()
BASE = "http://<tailscale-ip>:8798"

def call(method, path, payload=None, timeout=30):
    args = ['curl', '-s', '-x', PROXY, '--max-time', str(timeout), '-X', method, BASE + path]
    if payload is not None:
        args += ['-H', 'Content-Type: application/json', '-d', json.dumps(payload)]
    out = subprocess.run(args, capture_output=True, text=True).stdout
    try:
        return json.loads(out)
    except Exception:
        return {"raw": out}

if __name__ == "__main__":
    method = sys.argv[1]
    path = sys.argv[2]
    payload = json.loads(sys.argv[3]) if len(sys.argv) > 3 else None
    print(json.dumps(call(method, path, payload), indent=1))
