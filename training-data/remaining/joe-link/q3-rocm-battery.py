# q3-rocm-battery.py -- STEP 2e: Q3_K_XL battery + coding
# tasks on the PROVEN ROCm route (LM Studio's vendor
# llama-server 2.83.0, vendor bin on PATH), full GPU
# (-ngl 99 -fa 1 -ctk q8_0 -ctv q8_0, ctx 16384, t 12).
# The fork's llama-BENCH hit 200 tok/s on this file but
# its llama-SERVER crawls at 8.72 tok/s (fork server-path
# pathology); this run measures the Q3 on the production
# engine for a server-path number comparable to Arms 1/2.
# Coding tasks duplicated from q3-battery-coding.py.
# Guard: LM Studio empty. Tree killed. ASCII only.
import json
import os
import re
import subprocess
import sys
import time
import urllib.request

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

USER = r"~"
BACKEND = os.path.join(
    USER, ".lmstudio", "extensions", "backends",
    "llama.cpp-win-x86_64-amd-rocm-avx2-2.83.0")
VENDOR_BIN = os.path.join(
    USER, ".lmstudio", "extensions", "backends", "vendor",
    "win-llama-rocm-vendor-v6", "bin")
SERVER = os.path.join(BACKEND, "llama-server.exe")
WORK = r"D:\YourProject\moe-arm2"
Q3 = (r"~\.lmstudio\models\unsloth"
      r"\Qwen3-Coder-30B-A3B-Instruct-GGUF"
      r"\Qwen3-Coder-30B-A3B-Instruct-UD-Q3_K_XL.gguf")
PORT = 18099
BASE = f"http://127.0.0.1:{PORT}"
LM = "http://127.0.0.1:1298"
TMP = os.environ.get("TEMP", r"C:\Windows\Temp")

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

TASKS = [
    ("is_palindrome",
     "Write a Python function named is_palindrome that takes a "
     "string s and returns True if it is a palindrome, ignoring "
     "case and all non-alphanumeric characters, and False "
     "otherwise. Reply with only a Python code block containing "
     "the function definition. No example usage, no tests.",
     '''
assert is_palindrome("racecar") == True
assert is_palindrome("RaceCar") == True
assert is_palindrome("A man, a plan, a canal: Panama") == True
assert is_palindrome("hello") == False
assert is_palindrome("") == True
assert is_palindrome("No 'x' in Nixon") == True
assert is_palindrome("12321") == True
assert is_palindrome("12345") == False
'''),
    ("roman_to_int",
     "Write a Python function named roman_to_int that converts "
     "a Roman numeral string (standard subtractive notation, "
     "values 1 to 3999) to an integer. Reply with only a Python "
     "code block containing the function definition. No example "
     "usage, no tests.",
     '''
assert roman_to_int("III") == 3
assert roman_to_int("IV") == 4
assert roman_to_int("IX") == 9
assert roman_to_int("LVIII") == 58
assert roman_to_int("MCMXCIV") == 1994
assert roman_to_int("MMXXVI") == 2026
assert roman_to_int("CDXLIV") == 444
assert roman_to_int("XLII") == 42
'''),
    ("fizzbuzz_list",
     "Write a Python function named fizzbuzz_list that takes an "
     "integer n and returns a list of strings for the numbers "
     "1 through n: 'FizzBuzz' for multiples of both 3 and 5, "
     "'Fizz' for multiples of 3, 'Buzz' for multiples of 5, "
     "and the number as a string otherwise. Reply with only a "
     "Python code block containing the function definition. No "
     "example usage, no tests.",
     '''
r = fizzbuzz_list(15)
assert len(r) == 15
assert r[0] == "1" and r[1] == "2" and r[2] == "Fizz"
assert r[4] == "Buzz" and r[14] == "FizzBuzz"
r100 = fizzbuzz_list(100)
assert r100[99] == "Buzz" and r100[98] == "Fizz"
assert r100[29] == "FizzBuzz"
'''),
    ("flatten",
     "Write a Python function named flatten that takes a list "
     "whose elements are integers or (arbitrarily nested) lists "
     "of the same shape, and returns a single flat list of the "
     "integers in order. Reply with only a Python code block "
     "containing the function definition. No example usage, no "
     "tests.",
     '''
assert flatten([1, [2, [3, 4], 5], [], [6]]) == [1, 2, 3, 4, 5, 6]
assert flatten([]) == []
assert flatten([[[]]]) == []
assert flatten([1, 2, 3]) == [1, 2, 3]
assert flatten([[[1]], [[2, [3]]], 4]) == [1, 2, 3, 4]
'''),
    ("merge_intervals",
     "Write a Python function named merge_intervals that takes "
     "a list of [start, end] integer pairs and returns the "
     "merged list of non-overlapping intervals sorted by start, "
     "as a list of [start, end] lists. Intervals that touch at "
     "an endpoint (e.g. [1,4] and [4,5]) count as overlapping. "
     "Reply with only a Python code block containing the "
     "function definition. No example usage, no tests.",
     '''
def norm(res):
    return sorted([list(x) for x in res])
assert norm(merge_intervals([[1, 3], [2, 6], [8, 10], [15, 18]])) == [[1, 6], [8, 10], [15, 18]]
assert norm(merge_intervals([[1, 4], [4, 5]])) == [[1, 5]]
assert merge_intervals([]) == []
assert norm(merge_intervals([[6, 8], [1, 3], [2, 4]])) == [[1, 4], [6, 8]]
assert norm(merge_intervals([[1, 10], [2, 3]])) == [[1, 10]]
'''),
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


def ram_free():
    r = subprocess.run(
        ["powershell", "-NoProfile", "-Command",
         "(Get-CimInstance Win32_OperatingSystem) | "
         "ForEach-Object { '{0:N1}' -f "
         "($_.FreePhysicalMemory/1MB) }"],
        capture_output=True, text=True, timeout=60)
    return (r.stdout or "").strip()


def gpu_mem():
    try:
        r = subprocess.run(
            ["powershell", "-NoProfile", "-Command",
             "$d = (Get-Counter '\\GPU Adapter Memory(*)\\"
             "Dedicated Usage').CounterSamples | Measure-Object"
             " -Property CookedValue -Sum; "
             "$s = (Get-Counter '\\GPU Adapter Memory(*)\\"
             "Shared Usage').CounterSamples | Measure-Object "
             "-Property CookedValue -Sum; "
             "'{0:N0} {1:N0}' -f ($d.Sum/1MB), ($s.Sum/1MB)"],
            capture_output=True, text=True, timeout=45)
        parts = (r.stdout or "").strip().replace(",", "").split()
        if len(parts) >= 2:
            return (float(parts[0]), float(parts[1]))
    except Exception:
        pass
    return None


def chat(prompt, max_tokens):
    r = http(BASE, "/v1/chat/completions",
             {"messages": [{"role": "user", "content": prompt}],
              "max_tokens": max_tokens, "temperature": 0},
             timeout=1200)
    return (r["choices"][0]["message"]["content"],
            (r.get("timings", {}) or {}))


def extract_code(text):
    m = re.findall(r"```(?:python)?\s*\n(.*?)```", text, re.S)
    if m:
        return max(m, key=len)
    return text


def run_tests(name, code, tests):
    path = os.path.join(WORK, f"task2-{name}.py")
    with open(path, "w") as f:
        f.write(code + "\n" + tests +
                '\nprint("ALL TESTS PASSED")\n')
    try:
        r = subprocess.run([sys.executable, path],
                           capture_output=True, text=True,
                           timeout=30, cwd=WORK)
        if r.returncode == 0 and "ALL TESTS PASSED" in r.stdout:
            return True, ""
        err = (r.stderr or r.stdout or "").strip().splitlines()
        return False, (err[-1][:200] if err else "no output")
    except subprocess.TimeoutExpired:
        return False, "timeout 30s"
    except Exception as e:
        return False, repr(e)[:200]


print("=== guard ===", flush=True)
loaded = lm_loaded()
print("LM loaded:", loaded if loaded else "(none)", flush=True)
if loaded:
    print("ABORT.", flush=True)
    sys.exit(0)

logpath = os.path.join(TMP, "q3-rocm-server.log")
env = dict(os.environ)
env["PATH"] = (BACKEND + os.pathsep + VENDOR_BIN + os.pathsep
               + env.get("PATH", ""))
args = [SERVER, "-m", Q3, "--host", "127.0.0.1",
        "--port", str(PORT), "-c", "16384", "-t", "12",
        "-np", "1", "-ngl", "99", "-fa", "1", "-ctk", "q8_0",
        "-ctv", "q8_0"]
print("launch:", " ".join(args), flush=True)
proc = None
try:
    lf = open(logpath, "w")
    proc = subprocess.Popen(args, stdout=lf,
                            stderr=subprocess.STDOUT,
                            env=env, cwd=BACKEND)
    print("server pid:", proc.pid, flush=True)
    deadline = time.time() + 420
    healthy = False
    while time.time() < deadline:
        if proc.poll() is not None:
            print("SERVER EXITED EARLY, rc:", proc.returncode,
                  flush=True)
            break
        try:
            http(BASE, "/health", timeout=5)
            healthy = True
            break
        except Exception:
            time.sleep(4)
    if not healthy:
        print("NOT HEALTHY within 420s", flush=True)
        try:
            with open(logpath, errors="replace") as f:
                print(f.read()[-2500:], flush=True)
        except OSError:
            pass
        sys.exit(0)
    print("healthy; GPU:", gpu_mem(), "RAM free (GB):",
          ram_free(), flush=True)
    for p in (1, 2):
        rows = []
        for name, prompt in PROMPTS:
            content, tm = chat(prompt, 300)
            pps = tm.get("predicted_per_second", 0.0)
            pn = tm.get("predicted_n", 0)
            pp = tm.get("prompt_per_second", 0.0)
            rows.append(pps)
            print(f"  p{p} {name}: decode {pps:.2f} tok/s "
                  f"({pn} tok), prompt {pp:.1f} tok/s",
                  flush=True)
        print(f"  p{p} BATTERY MEAN: {sum(rows) / len(rows):.2f}"
              " tok/s", flush=True)
    print("--- coding tasks ---", flush=True)
    for name, prompt, tests in TASKS:
        content, tm = chat(prompt, 1000)
        code = extract_code(content)
        ok, err = run_tests(name, code, tests)
        print(f"  {name}: {'PASS' if ok else 'FAIL'}"
              + ("" if ok else f" -- {err}"), flush=True)
    print("GPU after:", gpu_mem(), flush=True)
finally:
    if proc is not None:
        subprocess.run(["taskkill", "/PID", str(proc.pid),
                        "/T", "/F"], capture_output=True,
                       text=True, timeout=30)
        print("tree killed", flush=True)
    time.sleep(5)
print("RAM free at end (GB):", ram_free(), flush=True)
print("Q3-ROCM-BATTERY DONE", flush=True)
