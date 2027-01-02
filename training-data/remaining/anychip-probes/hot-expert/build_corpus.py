#!/usr/bin/env python3
"""Build the 4-class histogram corpus (run at prep time, Joe-side).

Classes mirror Q-tip's real seat: SYOPHYTE build work = C++/Python code,
technical prose/docs, JSON + tool-call-shaped data, and math/reasoning
text. Each file targets ~100 KB (~25k tokens); the run measures exact
token counts from imatrix's own chunk log and the aggregator normalises
by hit counts, so exact sizes don't matter - class balance roughly does.

Sources are all local and already on disk (no downloads):
  coding : llama.cpp checkout sources (C++) + this VM's Python stdlib
  prose  : llama.cpp / ggml docs and READMEs + the AnyChip redesign paper
  json   : real AnyChip results JSONs (pretty + minified) + synthesised
           tool-call request/response records
  math   : seeded generator - arithmetic/algebra word problems WITH
           worked solutions (completion-shaped, not just questions)
Re-running reproduces byte-identical files (fixed seed, fixed sources).
"""
import glob
import json
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "corpus")
WS = os.path.expanduser("~/workspace")
TARGET = 100_000  # bytes per class, approx


def fill(chunks, target=TARGET):
    out, total = [], 0
    i = 0
    while total < target:
        c = chunks[i % len(chunks)]
        out.append(c)
        total += len(c)
        i += 1
    return "".join(out)[:target]


def read(p):
    with open(p, errors="replace") as f:
        return f.read()


def main():
    os.makedirs(OUT, exist_ok=True)

    # ---- coding ------------------------------------------------------
    code_chunks = []
    for pat in ("src/llama-graph.cpp", "src/llama-context.cpp",
                "common/common.cpp", "ggml/src/ggml.c"):
        p = os.path.join(WS, "upstream-speedup/llama.cpp", pat)
        if os.path.exists(p):
            code_chunks.append(read(p))
    for p in ("/usr/lib/python3.12/argparse.py", "/usr/lib/python3.12/json/encoder.py",
              "/usr/lib/python3.12/dataclasses.py", "/usr/lib/python3.12/pathlib.py"):
        if os.path.exists(p):
            code_chunks.append(read(p))
    if not code_chunks:
        print("no code sources found", file=sys.stderr)
        return 1

    # ---- prose -------------------------------------------------------
    prose_chunks = []
    for p in glob.glob(os.path.join(WS, "upstream-speedup/llama.cpp/docs/*.md"))[:12]:
        prose_chunks.append(read(p))
    for p in (os.path.join(WS, "upstream-speedup/llama.cpp/README.md"),
              os.path.join(WS, "anychip-redesign-paper/PAPER.md"),
              os.path.join(WS, "anychip-daily-research/2026-12-27.md")):
        if os.path.exists(p):
            prose_chunks.append(read(p))

    # ---- json --------------------------------------------------------
    json_chunks = []
    for p in glob.glob(os.path.join(WS, "anychip-probes/results-*.json"))[:8]:
        try:
            obj = json.loads(read(p))
        except Exception:
            continue
        json_chunks.append(json.dumps(obj, indent=2))
        json_chunks.append(json.dumps(obj, separators=(",", ":")))
    rng = random.Random(20261227)
    tools = ["read_file", "write_file", "run_job", "search_memory", "list_devices"]
    for i in range(400):
        rec = {"id": i, "role": "assistant",
               "tool_calls": [{"name": rng.choice(tools),
                               "arguments": {"path": f"src/module_{rng.randint(0, 400)}.cpp",
                                             "offset": rng.randint(0, 9000),
                                             "limit": rng.randint(10, 400)}}],
               "result": {"ok": rng.random() > 0.1, "ms": rng.randint(1, 4000)}}
        json_chunks.append(json.dumps(rec))

    # ---- math --------------------------------------------------------
    rng = random.Random(4242)
    names = ["Mara", "Devon", "Priya", "Tomas", "Ines", "Karl", "June", "Omar"]
    items = ["crates", "bolts", "panels", "cables", "bricks", "valves", "boards", "drums"]
    math_chunks = []
    for i in range(500):
        a, b, c = rng.randint(3, 480), rng.randint(2, 96), rng.randint(2, 40)
        n, it = rng.choice(names), rng.choice(items)
        total = a * b
        left = total - c * b
        math_chunks.append(
            f"Problem {i + 1}. {n} packs {a} boxes with {b} {it} in each box. "
            f"How many {it} is that in total, and how many remain after {c} full boxes are shipped?\n"
            f"Solution. Total = {a} x {b} = {total}. Shipped = {c} x {b} = {c * b}. "
            f"Remaining = {total} - {c * b} = {left}. Answer: {total} in total, {left} remaining.\n\n")
        x, t = rng.randint(2, 60), rng.randint(2, 30)
        math_chunks.append(
            f"Problem {i + 1}b. Solve {x} + 3t = {x + 3 * t} for t, showing each step.\n"
            f"Solution. Subtract {x} from both sides: 3t = {3 * t}. Divide by 3: t = {t}.\n\n")

    classes = {
        "coding": fill(code_chunks),
        "prose": fill(prose_chunks),
        "json": fill(json_chunks),
        "math": fill(math_chunks),
    }
    for name, text in classes.items():
        p = os.path.join(OUT, f"class-{name}.txt")
        with open(p, "w") as f:
            f.write(text)
        print(f"{p}: {len(text)} bytes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
