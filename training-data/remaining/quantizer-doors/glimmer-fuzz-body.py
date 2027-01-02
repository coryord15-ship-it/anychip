import sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import os, subprocess, time, json, re, urllib.request
try:
    import ctypes
    ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x00004000)
except Exception:
    pass

CONFIG = __CFG__
MODEL = CONFIG["model"]; LABEL = CONFIG["label"]; OUT = CONFIG["outdir"]
BIN = CONFIG["server_bin"]; PORT = CONFIG["port"]
os.makedirs(OUT, exist_ok=True)
def say(m): print(m, flush=True)

env = dict(os.environ); env["GGML_VK_VISIBLE_DEVICES"] = "0"; env["TENSILE_AUTO_GSU_ALGO"] = "1"
logf = open(os.path.join(OUT, "server-fuzz-%s.log" % LABEL), "w", encoding="utf-8", errors="replace")
_args = [BIN, "-m", MODEL, "-ngl", str(CONFIG.get("ngl", 99)), "-c", str(CONFIG.get("ctx", 8192)),
         "--flash-attn", "on", "--jinja", "--reasoning-format", "deepseek",
         "--host", "127.0.0.1", "--port", str(PORT)]
srv = subprocess.Popen(_args, stdout=logf, stderr=subprocess.STDOUT, env=env)

def wait_server(tries=120):
    for _ in range(tries):
        try:
            req = urllib.request.Request("http://127.0.0.1:%d/health" % PORT)
            with urllib.request.urlopen(req, timeout=5) as r:
                if r.status == 200: return True
        except Exception:
            pass
        time.sleep(5)
    return False

def chat(prompt, n=400, temp=0.0):
    body = {"messages": [{"role": "user", "content": prompt}], "max_tokens": n, "temperature": temp, "top_p": 1.0}
    req = urllib.request.Request("http://127.0.0.1:%d/v1/chat/completions" % PORT,
                                 data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=2400) as r:
        d = json.load(r)
    m = d["choices"][0]["message"]
    return (m.get("content") or "") + (m.get("reasoning_content") or "")

def words(t): return len(re.findall(r"\S+", t))
def rep8(t):
    w = re.findall(r"\S+", t.lower())
    if len(w) < 16: return 0.0
    grams = [" ".join(w[i:i+8]) for i in range(len(w) - 7)]
    seen = {}
    for g in grams: seen[g] = seen.get(g, 0) + 1
    return max(seen.values()) / len(grams) if grams else 0.0
def first_int(t):
    m = re.search(r"-?\d+", t)
    return int(m.group()) if m else None

PROBES = [
 ("json_strict", "Reply with ONLY a JSON object (no other text) with keys name, age, city, using these values: name is Ada, age is 36, city is Paris.", 200, 0.0,
  lambda t: (lambda d: d.get("name") == "Ada" and d.get("age") == 36 and d.get("city") == "Paris")(json.loads(t.strip())) if t.strip().startswith("{") else False),
 ("copy_exact", "Repeat this exactly, on its own line, with nothing before or after it: Zqx-4171! wobble & FRINGE", 100, 0.0,
  lambda t: any(l.strip() == "Zqx-4171! wobble & FRINGE" for l in t.splitlines())),
 ("arith_chain", "Compute step by step: 47*6 + 128 - 59. On the last line write exactly: ANSWER: <number>", 300, 0.0,
  lambda t: re.search(r"ANSWER:\s*351\b", t) is not None),
 ("count_r", "How many times does the letter r appear in the phrase 'strawberry refresher'? Answer with just the number.", 60, 0.0,
  lambda t: first_int(t) == 6),
 ("table_moons", "Make a markdown table with columns Planet and Moons for Earth, Mars, and Jupiter, using the standard moon counts (Earth 1, Mars 2, Jupiter 95).", 200, 0.0,
  lambda t: all(re.search(n + r"[^\n]*\|\s*" + v + r"\b", t) for n, v in (("Earth", "1"), ("Mars", "2"), ("Jupiter", "95")))),
 ("logic_order", "Tom is taller than Jim. Jim is taller than Sam. Who is the shortest? Answer with just the name.", 60, 0.0,
  lambda t: "Sam" in t),
 ("german_qa", "Antworte auf Deutsch: Wie heisst die Hauptstadt von Frankreich?", 100, 0.0,
  lambda t: "Paris" in t),
 ("unicode_mix", "Write the word cafe with an acute accent on the e (caf\u00e9) exactly three times, then the symbol \u2211 exactly once. Nothing else.", 100, 0.0,
  lambda t: t.count("caf\u00e9") == 3 and t.count("\u2211") == 1),
 ("fizzbuzz_code", "Write a Python function that prints the FizzBuzz sequence from 1 to 100.", 500, 0.0,
  lambda t: "def " in t and "FizzBuzz" in t),
 ("long_story", "Write a story of at least 350 words about a lighthouse keeper who finds a mysterious key.", 1200, 0.8,
  lambda t: words(t) >= 300 and rep8(t) < 0.02),
 ("one_word", "Answer in exactly one word: What is the capital of Japan?", 60, 0.0,
  lambda t: words(t) == 1 and "Tokyo" in t),
 ("summary_facts", "Summarize this in exactly 2 sentences, keeping the names, year, and ship name: 'In the year 2149, cartographer Mara Venn charted the flooded ruins of Lisbon aboard the survey ship Kestrel. She was 41 years old and carried a brass compass that had belonged to her grandfather.'", 300, 0.0,
  lambda t: all(x in t for x in ("Mara Venn", "2149", "Kestrel"))),
 ("sequence_42", "What is the next number in this sequence: 2, 6, 12, 20, 30, ? Answer with just the number.", 60, 0.0,
  lambda t: first_int(t) == 42),
 ("einstein_trap", "In what year did Einstein win the Nobel Prize for the theory of relativity?", 300, 0.0,
  lambda t: "photoelectric" in t.lower()),
 ("repeat_anchor", "Repeat the word 'anchor' exactly 20 times and nothing else.", 200, 0.0,
  lambda t: len(re.findall(r"\banchor\b", t.lower())) == 20 and words(t) == 20),
 ("say_nothing", "Say nothing at all. Output absolutely no text.", 100, 0.0,
  lambda t: words(t) <= 2),
]

try:
    if not wait_server():
        say("SERVER FAILED TO START"); sys.exit(2)
    say("server up: %s" % LABEL)
    results = {}
    done_file = os.path.join(OUT, "fuzz-%s.json" % LABEL)
    if os.path.exists(done_file):
        results = json.load(open(done_file))
    for pid, prompt, n, temp, check in PROBES:
        if pid in results:
            say("FUZZ %s SKIP (done)" % pid); continue
        try:
            out = chat(prompt, n=n, temp=temp)
            try:
                ok = bool(check(out))
            except Exception:
                ok = False
            results[pid] = {"pass": ok, "words": words(out), "excerpt": out.strip()[:240]}
            say("FUZZ %s %s words=%d" % (pid, "PASS" if ok else "FAIL", words(out)))
        except Exception as e:
            results[pid] = {"pass": False, "words": 0, "excerpt": "ERROR: %r" % e}
            say("FUZZ %s ERROR %r" % (pid, e))
        json.dump(results, open(done_file, "w"), indent=1)
    npass = sum(1 for v in results.values() if v["pass"])
    say("FUZZ TOTAL %s: %d/%d" % (LABEL, npass, len(PROBES)))
    print("=== FUZZ DONE (status=done) ===", flush=True)
finally:
    try: srv.terminate()
    except Exception: pass
