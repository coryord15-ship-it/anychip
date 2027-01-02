#!/usr/bin/env python3
"""Put Cory's question to Q-tip on the freshly loaded 128K
server: design a DLSS-comparable upscaling engine. Save the
full answer to ~/joe-link/gap-probe/qtip-dlss-answer.txt for
Joe to hand to Cory unedited."""
import subprocess, json

def run(cmd, timeout=900):
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return p.returncode, (p.stdout + p.stderr).strip()
    except subprocess.TimeoutExpired:
        return -99, "TIMEOUT"

payload = {
    "messages": [{"role": "user", "content": "Hey I want you to build me a DLSS comparable engine — an AI upscaling engine for games comparable to NVIDIA DLSS. Design it: what it takes as input from the game, how the upscaling works, how it handles motion and time, what hardware it runs on, and how a game would integrate it. Be concrete and technical."}],
    "max_tokens": 4096,
    "temperature": 0.7,
}
with open("~/joe-link/gap-probe/qtip-dlss-req.json", "w") as f:
    json.dump(payload, f)
rc, out = run("curl -s --max-time 1500 http://127.0.0.1:8080/v1/chat/completions "
              "-H 'Content-Type: application/json' -d @~/joe-link/gap-probe/qtip-dlss-req.json", 1560)
try:
    d = json.loads(out)
    msg = d["choices"][0]["message"]
    text = (msg.get("content") or "").strip()
    reasoning = (msg.get("reasoning_content") or "").strip()
    tim = d.get("timings", {})
    usage = d.get("usage", {})
    with open("~/joe-link/gap-probe/qtip-dlss-answer.txt", "w") as f:
        f.write(text + "\n")
    with open("~/joe-link/gap-probe/qtip-dlss-reasoning.txt", "w") as f:
        f.write(reasoning + "\n")
    print("ANSWER_CHARS:", len(text), "REASONING_CHARS:", len(reasoning), flush=True)
    print("USAGE:", json.dumps(usage), "TIMINGS:", json.dumps(tim)[:300], flush=True)
    print("ANSWER_HEAD: " + text[:600].replace("\n", " | "), flush=True)
except Exception as e:
    print("PARSE_FAIL:", e, "RAW:", out[:500], flush=True)
print("DONE_LOGIC", flush=True)
