import subprocess, json, re, os, hashlib
def run(cmd, timeout=300):
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return p.stdout + p.stderr
    except Exception as e:
        return f"ERR {e}"
fp = {}
fp["kernel"] = run("uname -r").strip()
v = run("cat /opt/rocm-7.2.4/.info/version 2>/dev/null || ls /opt/rocm-7.2.4/.info 2>/dev/null")
fp["rocm_version"] = v.strip().split("-")[0] if v.strip() else None
info = run("rocminfo 2>/dev/null | grep -E 'Name:|Compute Unit'")
devs, cur = [], None
for line in info.splitlines():
    m = re.search(r"Name:\s+(gfx\d+)", line)
    if m: cur = {"gfx": m.group(1), "cus": None}
    m2 = re.search(r"Compute Unit:\s+(\d+)", line)
    if m2 and cur is not None:
        cur["cus"] = int(m2.group(1)); devs.append(cur); cur = None
fp["devices"] = devs
# hipblaslt stock tables fingerprint (same two files kernel_pick2 hashes)
cands = ["/opt/rocm-7.2.4/lib/hipblaslt/library/TensileLibrary_lazy_gfx1201.dat",
         "/opt/rocm-7.2.4/share/hipblaslt/library/TensileLibrary_lazy_gfx1201.dat"]
h = hashlib.sha256()
found = False
for c in cands:
    if os.path.isfile(c):
        h.update(open(c, "rb").read()); found = True
fp["hipblaslt_tables_sha256"] = h.hexdigest() if found else None
print("FINGERPRINT:", json.dumps(fp), flush=True)
open(os.path.expanduser("~/tools/rocm-doctor/fingerprint-20261211.json"), "w").write(json.dumps(fp, indent=1))
print("DONE_FP", flush=True)
