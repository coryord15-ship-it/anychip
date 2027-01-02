# confirm2-server.py -- Bob review #16, points 2+3:
# ONE stacked server carrying BOTH changes at once
# (by Bob's design): env GGML_VK_DISABLE_MMVQ=1
# (N2's bench winner, +3.06% tg128) and
# --spec-type ngram-mod,ngram-map-k4v (N5's combo).
# On this one server, back to back:
#   (a) the N6 5-turn agent-loop replay, EXACTLY
#       as N6 ran it (same constructed turns, same
#       sampling temp 0.7 / top-p 0.8 / top-k 20,
#       max 500 tok) -- compare vs N6's 192.88
#       tok/s session figure;
#   (b) the matched 4-prompt chat battery, exact
#       E5 phase A1 method (warmup + 2 passes,
#       temp 0, 300 tok) -- compare vs E5's stacked
#       battery and the plain-server 194.44 ref.
# Because the env toggle and the combo ride
# together, gains cannot be split between them
# from this run alone. Clean-machine gate
# before launch. Server-reported timings only.
# ASCII only.
import json
import os
import re
import subprocess
import sys
import time
import urllib.request

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

VK = r"D:\YourProject\moe-arm2\vulkan-official\b12843"
SERVER = os.path.join(VK, "llama-server.exe")
Q3 = (r"~\.lmstudio\models\unsloth"
      r"\Qwen3-Coder-30B-A3B-Instruct-GGUF"
      r"\Qwen3-Coder-30B-A3B-Instruct-UD-Q3_K_XL.gguf")
LM = "http://127.0.0.1:1298"
PORT = 18099
BASE = f"http://127.0.0.1:{PORT}"
TMP = os.environ.get("TEMP", r"C:\Windows\Temp")
TRIP_SHARED_MB = 1500.0

FILE_A = "#!/usr/bin/env python3\n# joe_link.py \u2014 Joe-side client for the Joe Link agent on Cory's PC.\n#\n# Usage:\n#   joe_link.py ping\n#   joe_link.py submit <file.py> [--name NAME] [--timeout S] [--gpu]\n#   joe_link.py status <job-id>\n#   joe_link.py kill <job-id>\n#   joe_link.py clear\n#\n# Config: config.json beside this file:\n#   {\"base\": \"http://<tailscale-ip>:8799\", \"token\": \"...\"}\n# The token is read from the agent's token.txt (synced via Dropbox\n# from the PC's joe-link folder) when config.json has no token.\n# Requests to the PC go through the Tailscale proxy, same road as\n# the LM Studio calls: HTTPS_PROXY rewritten to port 3130.\n\nimport json\nimport os\nimport sys\nimport urllib.request\n\nHERE = os.path.dirname(os.path.abspath(__file__))\nCONFIG = os.path.join(HERE, \"config.json\")\n\n\ndef load_config():\n    cfg = {\"base\": \"http://<tailscale-ip>:8799\", \"token\": None}\n    if os.path.exists(CONFIG):\n        with open(CONFIG) as f:\n            cfg.update(json.load(f))\n    if not cfg.get(\"token\"):\n        local_token = os.path.join(HERE, \"token.txt\")\n        if os.path.exists(local_token):\n            with open(local_token) as f:\n                cfg[\"token\"] = f.read().strip()\n    return cfg\n\n\ndef opener():\n    proxy = os.environ.get(\"HTTPS_PROXY\") or os.environ.get(\n        \"https_proxy\") or \"\"\n    if proxy:\n        proxy = proxy.rsplit(\":\", 1)[0] + \":3130\"\n        return urllib.request.build_opener(\n            urllib.request.ProxyHandler(\n                {\"http\": proxy, \"https\": proxy}))\n    return urllib.request.build_opener()\n\n\ndef call(method, path, body=None, timeout=30):\n    cfg = load_config()\n    data = json.dumps(body).encode() if body is not None else None\n    req = urllib.request.Request(\n        cfg[\"base\"] + path, data=data, method=method,\n        headers={\"Content-Type\": \"application/json\",\n                 \"X-Joe-Token\": cfg.get(\"token\") or \"\"})\n    with opener().open(req, timeout=timeout) as r:\n        return json.loads(r.read().decode(\"utf-8\", \"replace\"))\n\n\ndef main(argv):\n    if len(argv) < 2:\n        print(__doc__)\n        return 2\n    cmd = argv[1]\n    if cmd == \"ping\":\n        print(json.dumps(call(\"GET\", \"/status\"), indent=1))\n    elif cmd == \"submit\":\n        path = argv[2]\n        name = os.path.splitext(os.path.basename(path))[0]\n        timeout_s, gpu = 1800, False\n        args = argv[3:]\n        for i, a in enumerate(args):\n            if a == \"--name\":\n                name = args[i + 1]\n            elif a == \"--timeout\":\n                timeout_s = int(args[i + 1])\n            elif a == \"--gpu\":\n                gpu = True\n        with open(path) as f:\n            code = f.read()\n        r = call(\"POST\", \"/jobs\",\n                 {\"name\": name, \"code\": code,\n                  \"timeout_s\": timeout_s, \"gpu\": gpu})\n        print(json.dumps(r))\n    elif cmd == \"status\":\n        print(json.dumps(call(\"GET\", f\"/jobs/{argv[2]}\"), indent=1))\n    elif cmd == \"kill\":\n        print(json.dumps(call(\"POST\", f\"/jobs/{argv[2]}/kill\", {})))\n    elif cmd == \"clear\":\n        print(json.dumps(call(\"POST\", \"/queue/clear\", {})))\n    else:\n        print(f\"unknown command: {cmd}\")\n        return 2\n    return 0\n\n\nif __name__ == \"__main__\":\n    sys.exit(main(sys.argv))\n"
FILE_B = "import json, os, subprocess, sys, threading, time\n\nBENCH = r\"D:\\YourProject\\moe-arm2\\vulkan-official\\b12843\\llama-bench.exe\"\nMODEL = (r\"~\\.lmstudio\\models\\unsloth\"\n         r\"\\Qwen3-Coder-30B-A3B-Instruct-GGUF\"\n         r\"\\Qwen3-Coder-30B-A3B-Instruct-UD-Q3_K_XL.gguf\")\nBASE_ARGS = [\"-m\", MODEL, \"-ngl\", \"99\", \"-fa\", \"1\",\n             \"-ctk\", \"q8_0\", \"-ctv\", \"q8_0\",\n             \"-p\", \"512,4096\", \"-n\", \"128\", \"-d\", \"0\", \"-r\", \"5\",\n             \"-o\", \"json\"]\n\ndef log(*a):\n    print(*a, flush=True)\n\ndef ps(cmd, timeout=120):\n    r = subprocess.run([\"powershell\", \"-NoProfile\", \"-Command\", cmd],\n                       capture_output=True, text=True, timeout=timeout)\n    return r.stdout\n\ndef gpu_mem():\n    out = ps(\"$d=(Get-Counter '\\\\GPU Adapter Memory(*)\\\\Dedicated Usage')\"\n             \".CounterSamples|Measure-Object -Property CookedValue -Sum;\"\n             \"$s=(Get-Counter '\\\\GPU Adapter Memory(*)\\\\Shared Usage')\"\n             \".CounterSamples|Measure-Object -Property CookedValue -Sum;\"\n             \"Write-Output ([math]::Round($d.Sum/1MB,1));\"\n             \"Write-Output ([math]::Round($s.Sum/1MB,1))\")\n    lines = [x.strip() for x in out.strip().splitlines() if x.strip()]\n    return float(lines[0]), float(lines[1])\n\ndef free_ram_gb():\n    out = ps(\"$o=Get-CimInstance Win32_OperatingSystem;\"\n             \"Write-Output ([math]::Round($o.FreePhysicalMemory/1MB,2))\")\n    return float(out.strip().splitlines()[-1])\n\ndef llama_procs():\n    out = subprocess.run([\"tasklist\"], capture_output=True, text=True,\n                         timeout=60).stdout.lower()\n    hits = [n for n in (\"llama-bench.exe\", \"llama-server.exe\",\n                        \"llama-cli.exe\") if n in out]\n    return hits\n\ndef gate(tag):\n    \"\"\"Returns (ok, info). PASS: RAM>8GB, shared<400MB, ded<2500MB, no llama procs.\"\"\"\n    try:\n        ram = free_ram_gb()\n        ded, shr = gpu_mem()\n        procs = llama_procs()\n    except Exception as e:\n        log(f\"GATE {tag}: ERROR {e}\")\n        return False, {}\n    ok = ram > 8.0 and shr < 400 and ded < 2500 and not procs\n    info = {\"ram_free_gb\": ram, \"ded_mb\": ded, \"shr_mb\": shr,\n            \"llama_procs\": procs}\n    log(f\"GATE {tag}: {'PASS' if ok else 'FAIL'} {info}\")\n    return ok, info\n\ndef wait_gate(tag, max_s=300):\n    t0 = time.time()\n    while True:\n        ok, info = gate(tag)\n        if ok:\n            return True, info\n        if time.time() - t0 > max_s:\n            return False, info\n        time.sleep(15)\n\ndef run_bench(label, env_extra, extra_args):\n    \"\"\"One bench arm with mid-run shared-memory sampling. Returns dict or None.\"\"\"\n    env = dict(os.environ)\n    for k in list(env):\n        if k.startswith(\"GGML_VK\") or k.startswith(\"GGML_CUDA\"):\n            del env[k]\n    env.update(env_extra)\n    cmd = [BENCH] + BASE_ARGS + extra_args\n    log(f\"RUN {label}: env={env_extra} extra={extra_args}\")\n    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE,\n                            stderr=subprocess.PIPE, text=True, env=env)\n    max_shr = [0.0]\n    stop = threading.Event()\n    def sampler():\n        while not stop.is_set():\n            try:\n                _, shr = gpu_mem()\n                if shr > max_shr[0]:\n                    max_shr[0] = shr\n            except Exception:\n                pass\n            stop.wait(5)\n    th = threading.Thread(target=sampler, daemon=True)\n    th.start()\n    try:\n        out, err = proc.communicate(timeout=1200)\n    except subprocess.TimeoutExpired:\n        proc.kill()\n        out, err = proc.communicate()\n        stop.set()\n        log(f\"RUN {label}: TIMEOUT\")\n        return {\"label\": label, \"ok\": False, \"reason\": \"timeout\",\n                \"max_shr_mb\": max_shr[0]}\n    stop.set()\n    rc = proc.returncode\n    res = {\"label\": label, \"ok\": False, \"rc\": rc,\n           \"max_shr_mb\": round(max_shr[0], 1), \"env\": env_extra,\n           \"extra\": extra_args}\n    if rc != 0:\n        res[\"reason\"] = f\"rc={rc}\"\n        res[\"tail\"] = out[-800:]\n        log(f\"RUN {label}: FAIL rc={rc} tail={out[-300:]}\")\n        return res\n    if max_shr[0] > 1000:\n        res[\"reason\"] = f\"shared spill {max_shr[0]:.0f} MB\"\n        log(f\"RUN {label}: DISCARD spill shared={max_shr[0]:.0f} MB\")\n        return res\n    try:\n        rows = json.loads(out[out.index(\"[\"):])\n    except Exception as e:\n        res[\"reason\"] = f\"parse: {e}\"\n        res[\"tail\"] = out[-800:]\n        log(f\"RUN {label}: PARSE FAIL {e} tail={out[-300:]}\")\n        return res\n    vals = {}\n    for row in rows:\n        np_, ng = row.get(\"n_prompt\"), row.get(\"n_gen\")\n        if ng == 0 and np_ == 512:\n            vals[\"pp512\"] = (row.get(\"avg_ts\"), row.get(\"stddev_ts\"))\n        elif ng == 0 and np_ == 4096:\n            vals[\"pp4096\"] = (row.get(\"avg_ts\"), row.get(\"stddev_ts\"))\n        elif np_ == 0 and ng == 128:\n            vals[\"tg128\"] = (row.get(\"avg_ts\"), row.get(\"stddev_ts\"))\n    if not all(k in vals for k in (\"pp512\", \"pp4096\", \"tg128\")):\n        res[\"reason\"] = f\"missing rows {list(vals)}\"\n        res[\"tail\"] = out[-800:]\n        return res\n    res.update({\"ok\": True, \"pp512\": vals[\"pp512\"],\n                \"pp4096\": vals[\"pp4096\"], \"tg128\": vals[\"tg128\"]})\n    log(f\"RUN {label}: OK pp512={vals['pp512']} pp4096={vals['pp4096']} \"\n        f\"tg128={vals['tg128']} max_shr={max_shr[0]:.0f} MB\")\n    return res\n\ndef arm(label, env_extra, extra_args):\n    \"\"\"Gate, run, and rerun once behind a fresh gate if invalid.\"\"\"\n    r = {\"label\": label, \"ok\": False, \"reason\": \"gate never passed\",\n         \"env\": env_extra, \"extra\": extra_args}\n    for attempt in (1, 2):\n        ok, info = wait_gate(f\"{label}#{attempt}\")\n        if not ok:\n            log(f\"ARM {label}: gate never passed (attempt {attempt})\")\n            continue\n        r = run_bench(label, env_extra, extra_args)\n        r[\"gate\"] = info\n        r[\"attempt\"] = attempt\n        if r[\"ok\"]:\n            return r\n        log(f\"ARM {label}: invalid ({r.get('reason')}), \"\n            f\"{'rerunning' if attempt == 1 else 'giving up'}\")\n        time.sleep(20)\n    return r\n\nresults = []\nlog(\"=== KNOB SWEEP START ===\")\nlog(\"bench:\", BENCH, \"exists:\", os.path.exists(BENCH))\nlog(\"model:\", MODEL, \"exists:\", os.path.exists(MODEL))\n\nKNOBS = [\n    (\"baseline\", {}),\n    (\"disable_coopmat\", {\"GGML_VK_DISABLE_COOPMAT\": \"1\"}),\n    (\"disable_f16\", {\"GGML_VK_DISABLE_F16\": \"1\"}),\n    (\"disable_stream_k\", {\"GGML_VK_DISABLE_STREAM_K\": \"1\"}),\n    (\"force_mmq\", {\"GGML_VK_FORCE_MMQ\": \"1\"}),\n]\nby_label = {}\nfor label, env in KNOBS:\n    r = arm(label, env, [])\n    results.append(r)\n    by_label[label] = r\n\nbase = by_label.get(\"baseline\", {})\nwinners = []\nif base.get(\"ok\"):\n    btg, bpp = base[\"tg128\"][0], base[\"pp4096\"][0]\n    for label, env in KNOBS[1:]:\n        r = by_label[label]\n        if r.get(\"ok\") and (r[\"tg128\"][0] > btg * 1.01 or\n                            r[\"pp4096\"][0] > bpp * 1.01):\n            winners.append((label, env))\n    log(f\"WINNERS (>+1% on tg128 or pp4096): {[w[0] for w in winners]}\")\n\nfinal_env = {}\nif len(winners) >= 2:\n    import itertools\n    for (l1, e1), (l2, e2) in itertools.combinations(winners, 2):\n        env = dict(e1); env.update(e2)\n        r = arm(f\"combo_{l1}+{l2}\", env, [])\n        results.append(r)\n        by_label[r[\"label\"]] = r\n    # final env = env of the best combo by tg128, else best single winner\n    combos = [r for r in results if r[\"label\"].startswith(\"combo_\") and r[\"ok\"]]\n    if combos:\n        best = max(combos, key=lambda r: r[\"tg128\"][0])\n        final_env = best[\"env\"]\n    else:\n        best = max((by_label[l] for l, _ in winners),\n                   key=lambda r: r[\"tg128\"][0])\n        final_env = best[\"env\"]\nelif len(winners) == 1:\n    final_env = winners[0][1]\nlog(f\"FINAL ENV for ubatch arms: {final_env}\")\n\nlog(\"=== UBATCH ARMS ===\")\nfor ub in (512, 1024, 2048):\n    r = arm(f\"ub{ub}\", final_env, [\"-ub\", str(ub)])\n    results.append(r)\n\nlog(\"=== FINAL GATE ===\")\nwait_gate(\"final\", max_s=120)\nlog(\"===SUMMARY===\")\nprint(json.dumps(results, indent=1), flush=True)\nlog(\"===END SUMMARY===\")\nlog(\"KNOB SWEEP DONE\")\n"

TOOL_STATUS = """$ python3 joe_link.py status 20261129-091500-bench-run
{
 "id": "20261129-091500-bench-run",
 "name": "bench-run",
 "state": "running",
 "kill_reason": null,
 "exit_code": null,
 "submitted_at": "2026-11-29 09:15:00",
 "started_at": "2026-11-29 09:15:01",
 "ended_at": null,
 "gpu": true,
 "output_tail": ""
}
(elapsed wall time for that one status call: 31.2 s)"""

TRACEBACK = """Traceback (most recent call last):
  File "knob-sweep.py", line 141, in wait_for_gate
    ded, shr = gpu_mem()
  File "knob-sweep.py", line 38, in gpu_mem
    return float(parts[0]), float(parts[1])
ValueError: could not convert string to float: '1.234,5'
(counter sample on this machine printed: 1.234,5 87,0)"""

TEST_OUT = """$ python3 -m pytest test_gate_helper.py -q
...                                                                      [100%]
3 passed in 0.41s"""

TURNS = [
    ("analyze-client",
     "You are helping me work on a small job-runner tool. "
     "Here is its client module, joe_link.py:\n\n```python\n"
     + FILE_A +
     "\n```\n\nAnalyze it: what does it do end to end, what "
     "commands does it expose, and where could it block for "
     "a long time or fail silently? Be specific, cite line "
     "behavior, keep it under 400 words."),
    ("diagnose-status",
     "Tool result from the client:\n\n```\n" + TOOL_STATUS +
     "\n```\n\nA single status call took 31.2 s while the "
     "job itself was fine. Using the client code from "
     "before, explain the most likely cause(s) of the slow "
     "call and propose a concrete fix. Under 400 words."),
    ("write-helper",
     "New file from the same project, a benchmark script "
     "called knob-sweep.py:\n\n```python\n" + FILE_B +
     "\n```\n\nIt checks GPU memory and free RAM before "
     "every bench arm by shelling out to PowerShell. Write "
     "a wait_for_gate(timeout_s=300) helper it could call "
     "instead of a single one-shot check: it should poll "
     "every 15 s, print each sample, and return the last "
     "sample when the gate passes or raise TimeoutError. "
     "Match the script's existing style and reuse its "
     "gpu_mem()/free_ram_gb() helpers. Output the code "
     "plus a two-line usage note."),
    ("fix-traceback",
     "Running the parse path on another machine produced "
     "this:\n\n```\n" + TRACEBACK + "\n```\n\nDiagnose the "
     "root cause and revise the parsing so this cannot "
     "happen, without breaking the normal en-US output "
     "format ('1234.5 87.0'). Show the revised function "
     "and say in one or two sentences why it is safe."),
    ("summarize",
     "Test run after the fix:\n\n```\n" + TEST_OUT +
     "\n```\n\nWrap up the session: what we changed across "
     "these files, what still worries you, and the single "
     "next step you would take. Under 300 words."),
]


def http(base, path, payload=None, timeout=30):
    url = base + path
    if payload is None:
        req = urllib.request.Request(url)
    else:
        req = urllib.request.Request(
            url, data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def lm_loaded():
    found = []

    def walk(node):
        if isinstance(node, dict):
            if node.get("state") == "loaded" and "id" in node:
                found.append(node["id"])
            for v in node.values():
                walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)

    walk(http(LM, "/api/v0/models", timeout=15))
    return found


def ram_free_gb():
    r = subprocess.run(
        ["powershell", "-NoProfile", "-Command",
         "(Get-CimInstance Win32_OperatingSystem) | "
         "ForEach-Object { '{0:N1}' -f "
         "($_.FreePhysicalMemory/1MB) }"],
        capture_output=True, text=True, timeout=60)
    try:
        return float((r.stdout or "0").strip().replace(",", ""))
    except ValueError:
        return -1.0


def gpu_mem():
    try:
        r = subprocess.run(
            ["powershell", "-NoProfile", "-Command",
             "$d = (Get-Counter '\\GPU Adapter Memory(*)\\"
             "Dedicated Usage').CounterSamples | "
             "Measure-Object -Property CookedValue -Sum; "
             "$s = (Get-Counter '\\GPU Adapter Memory(*)\\"
             "Shared Usage').CounterSamples | "
             "Measure-Object -Property CookedValue -Sum; "
             "'{0:N0} {1:N0}' -f ($d.Sum/1MB), ($s.Sum/1MB)"],
            capture_output=True, text=True, timeout=45)
        parts = (r.stdout or "").strip().replace(",", "").split()
        if len(parts) >= 2:
            return (float(parts[0]), float(parts[1]))
    except Exception:
        pass
    return None


def gate(tag):
    ok = True
    try:
        loaded = lm_loaded()
    except Exception as e:
        loaded = f"ERR {e!r}"
    ram = ram_free_gb()
    gpu = gpu_mem()
    print(f"  GATE[{tag}]: LM loaded: {loaded}; RAM free "
          f"{ram:.1f} GB; GPU (ded, shared MB): {gpu}",
          flush=True)
    if loaded or ram <= 8.0 or gpu is None \
            or gpu[1] > 400.0 or gpu[0] > 2500.0:
        ok = False
    print(f"  GATE[{tag}]: {'PASS' if ok else 'FAIL'}",
          flush=True)
    return ok


def gate_wait(tag, tries=6):
    for i in range(tries):
        if gate(f"{tag}#{i + 1}"):
            return True
        time.sleep(30)
    return False


def launch():
    logpath = os.path.join(TMP, "confirm2-server.log")
    args = [SERVER, "-m", Q3, "--host", "127.0.0.1",
            "--port", str(PORT), "-c", "16384",
            "-ctk", "q8_0", "-ctv", "q8_0",
            "-t", "12", "-np", "1", "-ngl", "99",
            "-fa", "1",
            "--ubatch-size", "2048",
            "--spec-type", "ngram-mod,ngram-map-k4v",
            "--jinja"]
    env = dict(os.environ)
    for k in list(env):
        if k.startswith("GGML_VK"):
            del env[k]
    env["GGML_VK_DISABLE_MMVQ"] = "1"
    print("LAUNCH:", " ".join(args), flush=True)
    print("ENV: GGML_VK_DISABLE_MMVQ=1 (all other "
          "GGML_VK_* stripped)", flush=True)
    lf = open(logpath, "w")
    proc = subprocess.Popen(args, stdout=lf,
                            stderr=subprocess.STDOUT,
                            cwd=VK, env=env)
    print("server pid:", proc.pid, flush=True)
    deadline = time.time() + 420
    healthy = False
    while time.time() < deadline:
        if proc.poll() is not None:
            print(f"SERVER EXITED EARLY rc={proc.returncode}",
                  flush=True)
            break
        try:
            http(BASE, "/health", timeout=5)
            healthy = True
            break
        except Exception:
            time.sleep(4)
    print("healthy:", healthy, flush=True)
    return proc, logpath, healthy


def kill_tree(proc):
    if proc is not None:
        subprocess.run(["taskkill", "/PID", str(proc.pid),
                        "/T", "/F"], capture_output=True,
                       text=True, timeout=30)
        print("server tree killed", flush=True)
    time.sleep(8)


PROMPT_EVAL_RE = re.compile(
    r"prompt eval time\s*=\s*([\d.]+) ms /\s*(\d+) tokens")
EVAL_RE = re.compile(
    r"(?<!prompt )eval time\s*=\s*([\d.]+) ms /\s*(\d+) tokens")


def log_since(logpath, pos):
    try:
        with open(logpath, encoding="utf-8",
                  errors="replace") as f:
            f.seek(pos)
            return f.read(), f.tell()
    except OSError:
        return "", pos


def log_size(logpath):
    try:
        return os.path.getsize(logpath)
    except OSError:
        return 0


# ---------- matched battery (exact E5 phase A1) ----------
PROMPTS = [
    ("code",
     "Write a Python function that implements a binary search tree "
     "with insert, delete, and in-order traversal. Include "
     "docstrings and example usage."),
    ("math",
     "Prove that the sum of the first n odd numbers equals n "
     "squared, then compute the sum of the first 500 odd numbers "
     "step by step."),
    ("story",
     "Write the opening of a fantasy story about a lighthouse "
     "keeper who finds a door in the sea caves below the "
     "lighthouse."),
    ("chat",
     "Explain how to change a bicycle tire, then give tips for "
     "avoiding flat tires in the future."),
]


def chat_full(messages, max_tokens, timeout=1200):
    payload = {"messages": messages,
               "max_tokens": max_tokens, "temperature": 0}
    r = http(BASE, "/v1/chat/completions", payload,
             timeout=timeout)
    content = ""
    try:
        content = r["choices"][0]["message"]["content"]
    except Exception:
        pass
    return r.get("timings") or {}, content


def run_battery():
    print("=== BATTERY (E5 phase A1 method) ===",
          flush=True)
    out = {"passes": [], "pass_means": [],
           "degraded": False}
    tm, _c = chat_full(
        [{"role": "user", "content": PROMPTS[0][1]}], 300)
    print(f"  warmup (code, not scored): decode "
          f"{tm.get('predicted_per_second', 0):.2f} tok/s",
          flush=True)
    for p in (1, 2):
        rows = []
        for name, prompt in PROMPTS:
            tm, _c = chat_full(
                [{"role": "user", "content": prompt}], 300)
            pps = tm.get("predicted_per_second", 0.0)
            pn = tm.get("predicted_n", 0)
            pp = tm.get("prompt_per_second", 0.0)
            dn = tm.get("draft_n", None)
            da = tm.get("draft_n_accepted", None)
            rows.append({"name": name, "decode": pps,
                         "pred_n": pn, "prompt_s": pp,
                         "draft_n": dn,
                         "draft_n_accepted": da})
            print(f"  B p{p} {name}: decode {pps:.2f} "
                  f"tok/s ({pn} tok), prompt {pp:.1f} "
                  f"tok/s, draft_n={dn} accepted={da}",
                  flush=True)
        mean = sum(r["decode"] for r in rows) / len(rows)
        out["passes"].append(rows)
        out["pass_means"].append(round(mean, 2))
        print(f"  B p{p} BATTERY MEAN: decode {mean:.2f} "
              "tok/s", flush=True)
        g = gpu_mem()
        ram_now = ram_free_gb()
        print(f"  after p{p}: GPU {g}; RAM free "
              f"{ram_now:.1f} GB", flush=True)
        if (g is not None and g[1] > TRIP_SHARED_MB) \
                or ram_now < 8.0:
            out["degraded"] = True
            print("  !! DEGRADED mid-battery "
                  "(shared/RAM trip)", flush=True)
    if out["pass_means"]:
        out["grand_mean"] = round(
            sum(out["pass_means"]) / len(out["pass_means"]),
            2)
        print(f"  B BATTERY GRAND MEAN: "
              f"{out['grand_mean']:.2f} tok/s (E5 stacked "
              "grand 294.87; E5 first-sight ~192.3-192.9; "
              "plain server ref 194.44; degraded="
              f"{out['degraded']})", flush=True)
    return out


print(f"FILE_A chars={len(FILE_A)} FILE_B chars={len(FILE_B)}",
      flush=True)
RESULTS = []
BATTERY = {}
proc = None
logpath = None
try:
    if not gate_wait("pre"):
        print("GATE NEVER PASSED", flush=True)
    else:
        proc, logpath, healthy = launch()
        if healthy:
            print(f"  GPU loaded: {gpu_mem()}; RAM free "
                  f"{ram_free_gb():.1f} GB", flush=True)
            messages = []
            for idx, (name, user_text) in enumerate(TURNS, 1):
                messages.append({"role": "user",
                                 "content": user_text})
                pos = log_size(logpath)
                payload = {
                    "messages": messages,
                    "max_tokens": 500,
                    "temperature": 0.7,
                    "top_p": 0.8,
                    "top_k": 20,
                }
                r = http(BASE, "/v1/chat/completions",
                         payload, timeout=1200)
                content = ""
                try:
                    content = r["choices"][0]["message"]["content"]
                except Exception:
                    pass
                tm = r.get("timings") or {}
                time.sleep(1.0)
                seg, _ = log_since(logpath, pos)
                pe = PROMPT_EVAL_RE.findall(seg)
                ev = EVAL_RE.findall(seg)
                processed = int(pe[-1][1]) if pe else None
                prompt_n = tm.get("prompt_n")
                cache_n = tm.get("cache_n")
                if cache_n is None and prompt_n is not None \
                        and processed is not None:
                    cache_n = prompt_n - processed
                row = {
                    "turn": idx, "name": name,
                    "prompt_n": prompt_n,
                    "cache_n": cache_n,
                    "processed": processed,
                    "prompt_ms": tm.get("prompt_ms"),
                    "prompt_per_second":
                        tm.get("prompt_per_second"),
                    "predicted_n": tm.get("predicted_n"),
                    "predicted_ms": tm.get("predicted_ms"),
                    "predicted_per_second":
                        tm.get("predicted_per_second"),
                    "draft_n": tm.get("draft_n"),
                    "draft_n_accepted":
                        tm.get("draft_n_accepted"),
                    "log_prompt_eval": pe[-1] if pe else None,
                    "log_eval": ev[-1] if ev else None,
                    "out_chars": len(content),
                    "reply_head": content[:180].replace(
                        "\n", " "),
                }
                RESULTS.append(row)
                print(f"TURN {idx} {name}: {json.dumps(row)}",
                      flush=True)
                messages.append({"role": "assistant",
                                 "content": content})
                g = gpu_mem()
                ram_now = ram_free_gb()
                print(f"  after turn {idx}: GPU {g}; RAM free "
                      f"{ram_now:.1f} GB", flush=True)
                if (g is not None and g[1] > TRIP_SHARED_MB) \
                        or ram_now < 8.0:
                    print("  !! DEGRADED (shared/RAM trip)",
                          flush=True)
            BATTERY.update(run_battery())
finally:
    kill_tree(proc)

# ---- aggregates ----
tot_pred_n = sum(r["predicted_n"] or 0 for r in RESULTS)
tot_pred_ms = sum(r["predicted_ms"] or 0 for r in RESULTS)
tot_prompt_n = sum(r["prompt_n"] or 0 for r in RESULTS)
tot_cache = sum(r["cache_n"] or 0 for r in RESULTS)
tot_proc = sum(r["processed"] or 0 for r in RESULTS)
tot_prompt_ms = sum(r["prompt_ms"] or 0 for r in RESULTS)
agg = {
    "turns": len(RESULTS),
    "total_predicted_n": tot_pred_n,
    "total_predicted_ms": round(tot_pred_ms, 1),
    "session_decode_tok_s": round(
        tot_pred_n / (tot_pred_ms / 1000.0), 2)
        if tot_pred_ms else None,
    "total_prompt_n": tot_prompt_n,
    "total_cache_n": tot_cache,
    "total_processed": tot_proc,
    "cache_share_pct": round(100.0 * tot_cache / tot_prompt_n, 1)
        if tot_prompt_n else None,
    "total_prompt_ms": round(tot_prompt_ms, 1),
    "total_server_ms": round(tot_prompt_ms + tot_pred_ms, 1),
}
print("AGGREGATE:", json.dumps(agg), flush=True)
print("BATTERY:", json.dumps(BATTERY), flush=True)

print("=== final state ===", flush=True)
r = subprocess.run(
    ["powershell", "-NoProfile", "-Command",
     "Get-Process llama-server -ErrorAction "
     "SilentlyContinue | ForEach-Object { $_.Id }"],
    capture_output=True, text=True, timeout=60)
print("llama-server processes left:",
      (r.stdout or "").strip() or "(none)", flush=True)
try:
    print("LM loaded:", lm_loaded() or "(none)", flush=True)
except Exception as e:
    print("LM check failed:", repr(e), flush=True)
print("RAM free (GB):", ram_free_gb(), flush=True)
print("GPU (ded, shared MB):", gpu_mem(), flush=True)
print("CONFIRM2 SERVER DONE", flush=True)
