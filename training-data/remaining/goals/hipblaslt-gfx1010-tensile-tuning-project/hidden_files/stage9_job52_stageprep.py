import subprocess, os
def run(cmd, timeout=900):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return (r.stdout + r.stderr)
LOG = os.path.expanduser('~/stage9_recon/job52.txt')
def emit(s):
    with open(LOG,'a') as fh: fh.write(s + "\n")
    print(s, flush=True)
emit("=== install library dir vs proof library dir ===")
emit(run("ls ~/hipblaslt-gfx1010-install/lib/hipblaslt/library/gfx1010/ 2>/dev/null || find ~/hipblaslt-gfx1010-install -name 'TensileLibrary*' | head; echo ---; ls ~/stage9-proof/lib-proof5/library/gfx1010/"))
emit("=== proof .s census (v-1 / s-1 operands) ===")
emit(run("find ~/stage9-proof/lib-proof5 -name '*.s' | head -5; for S in $(find ~/stage9-proof/lib-proof5 -name '*.s'); do echo \"$S\"; grep -m1 '\\.name: Cijk' \"$S\" | grep -oE 'MT[0-9]+x[0-9]+x[0-9]+'; grep -cE '(^|[^a-zA-Z0-9_])[vs]-1([^0-9]|$)' \"$S\"; done"))
emit("=== GridBased table: size -> solution index ===")
emit(run("/usr/bin/python3 - <<'PYEOF'\nimport yaml, os\np = os.path.expanduser('~/stage9-proof/proof-seed5/gfx1010_Cijk_Alik_Bljk_HSS_BH_Bias_HAS_SAV_UserArgs.yaml')\ndata = yaml.safe_load(open(p))\nprint('top-level items:', len(data))\nfor i, it in enumerate(data):\n    print(i, type(it).__name__, (len(it) if hasattr(it, '__len__') else it))\nPYEOF"))
print("DONE_STAGE9_JOB52", flush=True)
