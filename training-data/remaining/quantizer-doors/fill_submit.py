#!/usr/bin/env python3
"""fill_submit.py <name> <bodyfile> <cfg_json> <timeout_s> [max_wait_s] [tag]
Substitutes __CFG__ in the body with the JSON config, writes the filled body
to <bodyfile>.filled-<tag>, then delegates to wait_submit.py."""
import json, subprocess, sys, os

name, bodyfile, cfg, timeout_s = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
max_wait = sys.argv[5] if len(sys.argv) > 5 else "3600"
tag = sys.argv[6] if len(sys.argv) > 6 else "x"
body = open(bodyfile).read()
assert "__CFG__" in body, "no __CFG__ placeholder"
filled = body.replace("__CFG__", cfg)
out = f"{bodyfile}.filled-{tag}"
open(out, "w").write(filled)
print("filled body:", out, flush=True)
r = subprocess.run([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "wait_submit.py"),
                    name, out, timeout_s, max_wait])
sys.exit(r.returncode)
