import subprocess, json, sys
params = {"q": "'1EQ3HU1g-LE_75XqNNJuPStaBvv4KFWcw' in parents and trashed=false", "pageSize": 100}
result = subprocess.run(["/opt/hatch/bin/hatch_gws_cli","drive","files","list","--params", json.dumps(params)], capture_output=True, text=True)
print(result.stdout)
print(result.stderr, file=sys.stderr)
print("exit", result.returncode)
