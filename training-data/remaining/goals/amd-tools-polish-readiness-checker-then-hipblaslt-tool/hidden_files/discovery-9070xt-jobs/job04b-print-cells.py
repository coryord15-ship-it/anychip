import json, os, subprocess, sys
try:
    import numpy as np
except ImportError:
    if os.environ.get("DISCOVERY_REEXEC") != "1":
        os.environ["DISCOVERY_REEXEC"] = "1"
        os.execv("/usr/bin/python3", ["/usr/bin/python3", os.path.abspath(__file__)])
    raise
for f in ("cells_job04.json",):
    print(f + " " + json.dumps(json.load(open("~/discovery-9070xt/" + f))), flush=True)
print("DONE", flush=True)
