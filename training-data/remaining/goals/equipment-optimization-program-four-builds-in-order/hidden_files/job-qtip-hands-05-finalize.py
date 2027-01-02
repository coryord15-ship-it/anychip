import json, subprocess, datetime
PHASES = "~/joe-link/opt-hands-phases.json"
d = json.load(open(PHASES))
d["headline"] = ("Q-TIP HANDS \u2014 COMPLETE Dec 15, 2026. Tool-calling harness for Cory's local Qwen4 (llama-server, port 8080): "
  "SEE tools (GPU/system status, list/read/search files, processes, log tails) and DO tools (shell with timeout, write/append files, mkdir), "
  "hard safety rails (no erase/format, no sudo, denylist, bounded output). Self-test ALL PASS on VM and box (mocked model). "
  "Smoke test PASS: Q-tip loaded once on the champion profile (up 11:41:49 PM, down 11:42:38 PM EST), answered GPU status from system_status, "
  "listed a real directory, created + read back a scratch file \u2014 all real logged tool calls; network watch clean (zero outbound); "
  "unloaded and verified down. Installed at ~/qtip-hands on the box. Record: record-qtip-hands.md.")
d["items"][1]["state"] = "done"
d["items"][1]["note"] = "Harness built in ~/workspace/qtip-hands/ (hands.py, tools.py, selftest.py, qtip-up/down.sh, run-hands.sh, README). VM self-test: ALL PASS (30 checks)."
d["items"][2]["state"] = "done"
d["items"][2]["note"] = "Installed at ~/qtip-hands on the box; box self-test ALL PASS with the model down. First smoke attempt caught a health-check bug in qtip-up.sh (curl treated llama-server's 503 'loading' as up); fixed to require {\"status\": \"ok\"} and re-ran clean."
d["items"][4]["note"] = "Record: record-qtip-hands.md in this goal's hidden_files. Verdict: WORKS."
d["updated"] = datetime.datetime.now().strftime("%Y-%m-%dT%H:%M:%S")
open(PHASES, "w").write(json.dumps(d, ensure_ascii=False) + "\n")
print("PHASES_FINALIZED", [i["state"] for i in d["items"]], flush=True)
r = subprocess.run("pgrep -x llama-server || echo NO_LLAMA_SERVER; ss -tln 2>/dev/null | grep :8080 || echo PORT_8080_FREE; ls ~/qtip-hands/", shell=True, capture_output=True, text=True)
print(r.stdout, flush=True)
print("[done] qtip-hands-05-finalize")
