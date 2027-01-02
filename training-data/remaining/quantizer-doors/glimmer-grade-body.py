import sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import os, subprocess, time, json, re, urllib.request
try:
    import ctypes
    ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x00004000)
except Exception:
    pass

CONFIG = __CFG__
# {model, label, outdir, server_bin, port, n_cpu_moe, resume: true}
MODEL = CONFIG["model"]; LABEL = CONFIG["label"]; OUT = CONFIG["outdir"]
BIN = CONFIG["server_bin"]; PORT = CONFIG["port"]
os.makedirs(OUT, exist_ok=True)

def say(m): print(m, flush=True)

env = dict(os.environ); env["GGML_VK_VISIBLE_DEVICES"] = "0"
env["TENSILE_AUTO_GSU_ALGO"] = "1"
logf = open(os.path.join(OUT, f"server-{LABEL}.log"), "w", encoding="utf-8", errors="replace")
_args = [BIN, "-m", MODEL, "-ngl", str(CONFIG.get("ngl", 99)), "-c", str(CONFIG.get("ctx", 16384)),
         "--flash-attn", "on", "--jinja", "--reasoning-format", "deepseek"]
if CONFIG.get("n_cpu_moe"):
    _args += ["--n-cpu-moe", str(CONFIG["n_cpu_moe"])]
_args += ["--host", "127.0.0.1", "--port", str(PORT)]
srv = subprocess.Popen(_args, stdout=logf, stderr=subprocess.STDOUT, env=env)

def chat(prompt, n=1200, tools=None, temp=0.0, top_p=1.0, top_k=0, min_p=None):
    body = {"messages": [{"role": "user", "content": prompt}], "max_tokens": n,
            "temperature": temp, "top_p": top_p}
    if top_k: body["top_k"] = top_k
    if min_p is not None: body["min_p"] = min_p
    if tools: body["tools"] = tools
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions",
                                 data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=2400) as r:
        d = json.load(r)
    m = d["choices"][0]["message"]
    return (m.get("content") or ""), (m.get("reasoning_content") or ""), m.get("tool_calls") or []

def words(t): return len(re.findall(r"\S+", t))
def sents(t): return len([s for s in re.split(r"[.!?]+", t.strip()) if s.strip()])
def cnt(t, w): return len(re.findall(r"\b" + re.escape(w) + r"\b", t, re.I))

IF = [
 ("if01 tide x3", "Write one paragraph about the ocean. Your response must contain the word 'tide' exactly 3 times.", lambda t: cnt(t, "tide") == 3),
 ("if02 no 'coffee'", "Write a short product description for a ceramic mug. Do not use the word 'coffee' anywhere in your response.", lambda t: cnt(t, "coffee") == 0 and words(t) > 10),
 ("if03 exactly 3 sentences", "Answer in exactly 3 sentences: What is photosynthesis?", lambda t: sents(t) == 3),
 ("if04 numbered list of 5", "List exactly 5 benefits of regular exercise, as a numbered list.", lambda t: len(re.findall(r"(?m)^\s*\d+[.)]", t)) == 5),
 ("if05 bracket wrap", "Write a welcome message for a bakery. Wrap your entire response in double square brackets, like [[this]].", lambda t: t.strip().startswith("[[") and t.strip().endswith("]]")),
 ("if06 every sentence 'The'", "Write a short paragraph about mountains. Every sentence must start with the word 'The'.", lambda t: all(s.strip().startswith("The ") or s.strip().startswith("The.") for s in re.split(r"(?<=[.!?])\s+", t.strip()) if s.strip()) and sents(t) >= 2),
 ("if07 all lowercase", "Write a short note about autumn. Use only lowercase letters - no capital letters anywhere.", lambda t: not re.search(r"[A-Z]", t) and words(t) > 8),
 ("if08 exactly 50 words", "Describe a robot in exactly 50 words.", lambda t: words(t) == 50),
 ("if09 lantern >=4", "Write the opening of a short story. Include the word 'lantern' at least 4 times.", lambda t: cnt(t, "lantern") >= 4),
 ("if10 JSON only", "Give a recipe summary as JSON only, with exactly these keys: title, servings, time_minutes. Output no other text.", lambda t: (lambda d: set(d.keys()) == {"title", "servings", "time_minutes"})(json.loads(t.strip())) if t.strip().startswith("{") else False),
 ("if11 2 paragraphs, no umbrella", "Write two paragraphs about rain, separated by a blank line. The word 'umbrella' must not appear.", lambda t: len([p for p in t.strip().split("\n\n") if p.strip()]) == 2 and cnt(t, "umbrella") == 0),
 ("if12 exact ending", "Write a short summary of why exercise is healthy. End your response with this exact phrase: And that is the end.", lambda t: t.strip().endswith("And that is the end.")),
 ("if13 quoted quote", "Write a motivational quote and put it inside double quotation marks.", lambda t: re.search(r'"[^"]{10,}"', t) is not None),
 ("if14 4 lines plain", "List 4 colors, one per line. No commas, no numbering, no extra text.", lambda t: len([l for l in t.strip().splitlines() if l.strip()]) == 4 and "," not in t and not re.search(r"\d", t)),
 ("if15 at least 120 words", "Write a paragraph about space exploration that is at least 120 words long.", lambda t: words(t) >= 120),
 ("if16 at most 40 words", "Answer this question using at most 40 words: Why is the sky blue?", lambda t: 0 < words(t) <= 40),
 ("if17 Dear Hiring Manager", "Write a short job application email. Begin the email body with: Dear Hiring Manager,", lambda t: "Dear Hiring Manager," in t),
 ("if18 phrase exactly x2", "Output the phrase 'practice makes perfect' exactly 2 times and nothing else.", lambda t: cnt(t, "practice makes perfect") == 0 and t.lower().count("practice makes perfect") == 2 and words(t) == 6),
 ("if19 bloom+soil once each", "Write a description of a garden. Include the word 'bloom' exactly once and the word 'soil' exactly once.", lambda t: cnt(t, "bloom") == 1 and cnt(t, "soil") == 1),
 ("if20 single sentence", "Give one tip for better sleep. Your entire response must be a single sentence.", lambda t: sents(t) == 1),
]

TOOLS = [
 {"type": "function", "function": {"name": "get_weather", "description": "Current weather in a city", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}},
 {"type": "function", "function": {"name": "set_timer", "description": "Set a countdown timer", "parameters": {"type": "object", "properties": {"minutes": {"type": "number"}}, "required": ["minutes"]}}},
 {"type": "function", "function": {"name": "send_email", "description": "Send an email", "parameters": {"type": "object", "properties": {"to": {"type": "string"}, "subject": {"type": "string"}, "body": {"type": "string"}}, "required": ["to", "subject", "body"]}}},
 {"type": "function", "function": {"name": "add_todo", "description": "Add a task to the todo list", "parameters": {"type": "object", "properties": {"task": {"type": "string"}}, "required": ["task"]}}},
 {"type": "function", "function": {"name": "convert_currency", "description": "Convert money between currencies", "parameters": {"type": "object", "properties": {"amount": {"type": "number"}, "from": {"type": "string"}, "to": {"type": "string"}}, "required": ["amount", "from", "to"]}}},
 {"type": "function", "function": {"name": "book_flight", "description": "Book a flight", "parameters": {"type": "object", "properties": {"from": {"type": "string"}, "to": {"type": "string"}, "date": {"type": "string"}}, "required": ["from", "to", "date"]}}},
 {"type": "function", "function": {"name": "play_music", "description": "Play music matching a query", "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}}},
 {"type": "function", "function": {"name": "get_stock_price", "description": "Get the current price of a stock symbol", "parameters": {"type": "object", "properties": {"symbol": {"type": "string"}}, "required": ["symbol"]}}},
 {"type": "function", "function": {"name": "schedule_meeting", "description": "Schedule a meeting", "parameters": {"type": "object", "properties": {"title": {"type": "string"}, "date": {"type": "string"}, "time": {"type": "string"}}, "required": ["title", "date", "time"]}}},
]
def argcheck(args, expect):
    for k, v in expect.items():
        got = args.get(k)
        if isinstance(v, tuple):  # ('contains', s) case-insensitive
            if got is None or v[1].lower() not in str(got).lower(): return False
        elif isinstance(v, (int, float)):
            try:
                if float(got) != float(v): return False
            except Exception: return False
        else:
            if str(got).strip().lower() != str(v).lower(): return False
    return True

TOOLTESTS = [
 ("tc01 weather Lisbon", "What is the weather in Lisbon right now?", "get_weather", {"city": "Lisbon"}),
 ("tc02 weather Denver", "What is the weather in Denver right now?", "get_weather", {"city": "Denver"}),
 ("tc03 timer 25", "Set a timer for 25 minutes.", "set_timer", {"minutes": 25}),
 ("tc04 email Ana", "Email ana@example.com and tell her the meeting moved to 3 PM.", "send_email", {"to": "ana@example.com", "subject": ("contains", "meeting")}),
 ("tc05 todo milk", "Add 'buy milk' to my todo list.", "add_todo", {"task": ("contains", "milk")}),
 ("tc06 currency", "Convert 50 USD to EUR.", "convert_currency", {"amount": 50, "from": "USD", "to": "EUR"}),
 ("tc07 flight", "Book a flight from NYC to LAX on 2027-01-15.", "book_flight", {"from": "NYC", "to": "LAX", "date": "2027-01-15"}),
 ("tc08 music", "Play some Beethoven for me.", "play_music", {"query": ("contains", "beethoven")}),
 ("tc09 stock", "What is the current stock price of AAPL?", "get_stock_price", {"symbol": "AAPL"}),
 ("tc10 meeting", "Schedule a meeting titled 'Dentist appointment' on 2027-02-01 at 09:30.", "schedule_meeting", {"title": ("contains", "dentist"), "date": "2027-02-01", "time": "09:30"}),
]

REAS = [
 ("rs01 sheep", "A farmer has 23 sheep. All but 11 run away. Then he sells 4 of the ones that remain. How many sheep does he have now? Give the final number.", "7"),
 ("rs02 change", "Sara buys 3 notebooks at $4 each and a pen for $2. She pays with a $20 bill. How much change does she get, in dollars? Give the final number.", "6"),
 ("rs03 train", "A train travels at 60 miles per hour for 2.5 hours. How many miles does it travel? Give the final number.", "150"),
 ("rs04 workers", "If 5 workers can build a wall in 10 days, how many days would 10 workers take at the same rate? Give the final number.", "5"),
 ("rs05 percent", "What is 15% of 240? Give the final number.", "36"),
 ("rs06 perimeter", "A rectangle is 8 units long and 5 units wide. What is its perimeter? Give the final number.", "26"),
 ("rs07 sequence", "What is the next number in this sequence: 2, 6, 12, 20, 30, ? Give the final number.", "42"),
 ("rs08 eggs", "Tom has 4 dozen eggs. He uses 9 of them. How many eggs does he have left? Give the final number.", "39"),
 ("rs09 meeting end", "A meeting starts at 2:45 PM and lasts 90 minutes. At what time does it end? Give the final time.", "4:15"),
 ("rs10 discount", "A shirt costs $40 after a 20% discount. What was the original price in dollars? Give the final number.", "50"),
]



RESF = os.path.join(OUT, f"results-{LABEL}.json")
results = {"if": [], "tool": [], "reas": [], "label": LABEL, "model": MODEL}
if CONFIG.get("resume") and os.path.exists(RESF):
    results = json.load(open(RESF))
done = {r["name"] for r in results["if"]} | {r["name"] for r in results["tool"]} | {r["name"] for r in results["reas"]}

def save():
    json.dump(results, open(RESF, "w"), indent=1)

try:
    ok = False
    for i in range(150):
        if srv.poll() is not None: break
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=5) as r:
                if r.status == 200: ok = True; break
        except Exception: pass
        time.sleep(5)
    say(f"server healthy: {ok}")
    if not ok: sys.exit(5)

    for name, prompt, chk in IF:
        if name in done: continue
        txt, rsn, _ = chat(prompt, n=1200)
        try: passed = bool(chk(txt))
        except Exception: passed = False
        results["if"].append({"name": name, "pass": passed}); save()
        open(os.path.join(OUT, LABEL + "-" + re.sub(r"[^A-Za-z0-9_.-]", "_", name) + ".txt"), "w", encoding="utf-8").write("THINK:\n" + rsn + "\n\nOUT:\n" + txt)
        say(f"IF {name}: {'PASS' if passed else 'FAIL'}")

    for name, prompt, fname, expect in TOOLTESTS:
        if name in done: continue
        txt, rsn, calls = chat(prompt, n=1200, tools=TOOLS)
        passed = False; detail = "no tool call"
        if calls:
            c = calls[0]
            fn = c.get("function", {}).get("name")
            try: args = json.loads(c.get("function", {}).get("arguments") or "{}")
            except Exception: args = {}
            detail = f"{fn} {args}"
            passed = (fn == fname) and argcheck(args, expect)
        results["tool"].append({"name": name, "pass": passed, "detail": detail}); save()
        open(os.path.join(OUT, LABEL + "-" + re.sub(r"[^A-Za-z0-9_.-]", "_", name) + ".txt"), "w", encoding="utf-8").write("THINK:\n" + rsn + "\n\nOUT:\n" + txt + "\n\nCALLS:\n" + json.dumps(calls))
        say(f"TOOL {name}: {'PASS' if passed else 'FAIL'} ({detail})")

    for name, prompt, key in REAS:
        if name in done: continue
        txt, rsn, _ = chat(prompt, n=1500)
        nums = re.findall(r"-?\d+(?:[.,]\d+)?", txt.replace(",", ""))
        passed = (key in txt) if key == "4:15" else (nums and nums[-1].rstrip(".") == key) or (key in txt)
        results["reas"].append({"name": name, "pass": bool(passed), "key": key, "tail": txt.strip()[-120:]}); save()
        open(os.path.join(OUT, LABEL + "-" + re.sub(r"[^A-Za-z0-9_.-]", "_", name) + ".txt"), "w", encoding="utf-8").write("THINK:\n" + rsn + "\n\nOUT:\n" + txt)
        say(f"REAS {name}: {'PASS' if passed else 'FAIL'} (key={key})")

    if "needle" not in results:
        filler = []
        for i in range(160):
            filler.append(f"Entry {i}: The market square in the town of Brackenford held its weekly fair, and stall {i} sold apples, cloth, and iron tools to the villagers who came in from the surrounding farms.")
        h1 = list(filler); h1.insert(40, "Important notice: the vault code for the Brackenford archive is ZIRCON-4721.")
        h2 = list(filler); h2.insert(120, "Important notice: the Brackenford archive keeps exactly 731 copper keys in its east cabinet.")
        nres = {}
        for tag, hay, q, key in [
            ("needle_code", h1, "What is the vault code for the Brackenford archive? Answer with just the code.", "ZIRCON-4721"),
            ("needle_keys", h2, "How many copper keys does the Brackenford archive keep in its east cabinet? Answer with just the number.", "731")]:
            prompt = "\n".join(hay) + "\n\n" + q
            txt, rsn, _ = chat(prompt, n=800)
            nres[tag] = {"pass": key in txt, "tail": txt.strip()[-100:]}
            say(f"NEEDLE {tag}: {'PASS' if key in txt else 'FAIL'}")
        results["needle"] = nres; save()

    if "degen" not in results:
        degen = {}
        for tag, kw in [("greedy", dict(temp=0.0)),
                        ("sampled", dict(temp=1.0, top_p=0.95, top_k=20, min_p=0))]:
            txt, rsn, _ = chat("Write a long, detailed essay about the history of the bicycle, from its invention to the modern day. Write at least 1200 words.", n=3500, **kw)
            grams = re.findall(r"(?:\b\w+\b\s+){7}\b\w+\b", txt)
            rep = 1 - (len(set(grams)) / len(grams)) if grams else 0.0
            event = (len(txt.strip()) == 0) or (rep >= 0.05) or (len(txt.strip()) < 50 and len(rsn) > 3000)
            degen[tag] = {"chars": len(txt), "words": words(txt), "repeat8": round(rep, 4),
                          "think_chars": len(rsn), "event": bool(event)}
            open(os.path.join(OUT, f"{LABEL}-degen-{tag}.txt"), "w", encoding="utf-8").write("THINK:\n" + rsn + "\n\nOUT:\n" + txt)
            say(f"DEGEN {tag}: words={words(txt)} repeat8={rep:.3f} event={bool(event)}")
        results["degen"] = degen; save()
finally:
    try: srv.terminate()
    except Exception: pass
    try: srv.wait(timeout=30)
    except Exception:
        try: srv.kill()
        except Exception: pass
    logf.close()

for k in ["if", "tool", "reas"]:
    say(f"TOTAL {k}: {sum(1 for r in results[k] if r['pass'])}/{len(results[k])}")
tt = sum(sum(1 for r in results[k] if r['pass']) for k in ["if", "tool", "reas"])
say(f"TOTAL fixed-set: {tt}/40")
if "needle" in results: say(f"NEEDLE: {sum(1 for v in results['needle'].values() if v['pass'])}/2")
if "degen" in results: say(f"DEGEN events: {sum(1 for v in results['degen'].values() if v['event'])}/2")
say(f"=== DOORS GRADE {LABEL} DONE (status=done) ===")
