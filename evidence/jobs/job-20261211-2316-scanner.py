import subprocess, os, time, json, re, statistics, base64, sys

def run(cmd, timeout=120, env=None):
    e = dict(os.environ); e["PATH"] = "/opt/rocm/bin:" + e.get("PATH", "")
    if env: e.update(env)
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, env=e)
        return p.returncode, (p.stdout + p.stderr).strip()
    except subprocess.TimeoutExpired:
        return -99, "TIMEOUT"

print("SCANNER START", flush=True)
# session start: Q-tip down ONCE, stays down across all session jobs (Cory 23:13)
for pat in ["llama-server", "ggml-rpc-server", "llama-bench", "llama-cli", "proof1201"]:
    run(f"pkill -f '[{pat[0]}]{pat[1:]}'")
time.sleep(3)
_, ps = run("pgrep -a -f '[l]lama-server' | head -2")
print("QTIP_DOWN" if not ps else "QTIP_STILL_UP", flush=True)
run("sudo rocm-smi -d 0 --setperflevel high 2>&1 | head -2")

D = "/home/user/scanner"
os.makedirs(D, exist_ok=True)
with open(os.path.join(D, "gemm_predict.py"), "wb") as f:
    f.write(base64.b64decode('IyEvdXNyL2Jpbi9lbnYgcHl0aG9uMwoiIiJnZW1tX3ByZWRpY3QucHkgLSByb29mbGluZSBwcmVkaWN0aW9uIGZvciBHRU1NIHNoYXBlcyBvbiBnZngxMjAxLgoKQW5zd2VycywgZm9yIEFOWSBzaGFwZSBhbmQgZHR5cGUgLSBpbmNsdWRpbmcgb25lcyBuZXZlciBzd2VwdCBvciBiZW5jaGVkIC0KIndoYXQgc2hvdWxkIGEgZ29vZCBrZXJuZWwgcGljayBicmluZyB0byB0aGUgdGFibGU/IiBzbyBhbiB1bnNlZW4gc2hhcGUKY2FuIGJlIHRyaWFnZWQgYmVmb3JlIGFueW9uZSBzcGVuZHMgc3dlZXAgdGltZSBvbiBpdDoKCiAgcHJlZGljdGVkIGFjaGlldmFibGUgVEYgYmFuZCA9IGVmZmljaWVuY3kgYmFuZCB4IHJvb2ZsaW5lIFRGCiAgcm9vZmxpbmUgVEYgPSBtaW4oY29tcHV0ZSByb29mLCBiYW5kd2lkdGggcm9vZikKICAgIGNvbXB1dGUgcm9vZiAgID0gY2FyZCBwZWFrIFRGIGZvciB0aGUgZHR5cGUKICAgIGJhbmR3aWR0aCByb29mID0gMipNKk4qSyAvIG1pbi10cmFmZmljLWJ5dGVzICogbWVtb3J5IGJhbmR3aWR0aAogIG1pbiB0cmFmZmljID0gcmVhZCBBICsgcmVhZCBCIG9uY2UsIHdyaXRlIEMgb25jZSAocGVyZmVjdCByZXVzZSBib3VuZCkKCkVmZmljaWVuY3kgYmFuZCAwLjYwLTAuODggb2Ygcm9vZmxpbmUsIGNhbGlicmF0ZWQgb24gdGhlIERlYyAxMC0xMSwgMjAyNgpyZWNvcmQgKHNlZSAtLWNhbGlicmF0ZSkuIFdvcmtpbmcgc2V0cyB0aGF0IGZpdCB0aGUgNjQgTUIgSW5maW5pdHkgQ2FjaGUKYXJlIHByaWNlZCBhdCBhIGNhbGlicmF0ZWQgZWZmZWN0aXZlIElDIGJhbmR3aWR0aCwgbm90IERSQU0gYmFuZHdpZHRoIC0KdHdvIHJlY29yZCB3aW5uZXJzIGJlYXQgdGhlIERSQU0gcm9vZmxpbmUgb3V0cmlnaHQsIHdoaWNoIGlzIHdoYXQgZXhwb3NlZAp0aGUgbWlzc2luZyB0aWVyLiBTaGFwZXMgdW5kZXIgfjQgR0ZMT1AgYXJlIGxhdW5jaC90YWlsIGRvbWluYXRlZDoKcm9vZmxpbmUgb3ZlcmVzdGltYXRlcyB0aGVtIGFuZCB0aGUgdG9vbCBzYXlzIHNvIGluc3RlYWQgb2YgY2xhc3NpZnlpbmcuCkJhbmRzIGFyZSB0cmlhZ2UsIG5vdCB2ZXJkaWN0cyAtIHRoZSBzY2FubmVyIGNvbmZpcm1zIHdpdGggYSByZWFsIHN3ZWVwLgoKQ2FyZCBjb25zdGFudHMgKFJYIDkwNzAgWFQgLyBnZngxMjAxKSB3aXRoIHNvdXJjZXM6CiAgbWVtb3J5IGJhbmR3aWR0aCA2NDAgR0IvcyAgICAgICAgUFVCTElTSEVEIChHRERSNiAyMCBHYnBzLCAyNTYtYml0KQogIEZQMTYvQkYxNiBtYXRyaXggcGVhayAxOTQgVEYgICAgIERFUklWRUQgKDY0IENVIHggMTAyNCBGTE9QL2NsayBXTU1BIHgKICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAyLjk3IEdIeiBib29zdCkgLSBjb25zaXN0ZW50IHdpdGggdGhlCiAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgYmVzdCBtZWFzdXJlZCAxNzEuNiBURiA9IDAuODggb2Ygcm9vZgogIEZQOCBtYXRyaXggcGVhayAzODkgVEYgICAgICAgICAgIERFUklWRUQgKDJ4IEZQMTYgcmF0ZSwgUkROQTQgV01NQSkKICBJTlQ4IHBlYWsgMzg5IFRGICAgICAgICAgICAgICAgICBERVJJVkVEICgyeCBGUDE2IHJhdGUpCiAgRlAzMiBwZWFrIDQ4LjcgVEYgICAgICAgICAgICAgICAgREVSSVZFRCAoNjQgQ1UgeCAyNTYgRkxPUC9jbGsgeCAyLjk3IEdIeikKICBURjMyOiBubyBkZWRpY2F0ZWQgdGVuc29yIHBhdGggaW4gaGlwQkxBU0x0IG9uIFJETkE0IC0gcHJpY2VkIGFzIEZQMzIKICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAoQVNTVU1QVElPTiwgbGFiZWxsZWQpCgpVc2FnZToKICBnZW1tX3ByZWRpY3QucHkgLS1zaGFwZSAxMDI0LDIwNDgsMjA0OCBbLS1kdHlwZSBmcDE2XSBbLS1tZWFzdXJlZCA0NS42XQogIGdlbW1fcHJlZGljdC5weSAtLWNhbGlicmF0ZSAgICAgIyBjaGVjayB0aGUgbW9kZWwgYWdhaW5zdCB0aGUgcmVjb3JkCiIiIgppbXBvcnQgYXJncGFyc2UKaW1wb3J0IHN5cwoKQ0FSRCA9IHsKICAgICJid19nYnMiOiA2NDAuMCwKICAgICJpY19tYiI6IDY0LjAsICAgICAgICAjIEluZmluaXR5IENhY2hlIHNpemUsIFBVQkxJU0hFRCBmb3IgUlggOTA3MCBYVAogICAgImljX2J3X2dicyI6IDE2MDAuMCwgICMgZWZmZWN0aXZlIElDIGJhbmR3aWR0aCwgQ0FMSUJSQVRFRCBmcm9tIHRoZSByZWNvcmQKICAgICAgICAgICAgICAgICAgICAgICAgICAjICh0d28gSUMtcmVzaWRlbnQgd2lubmVycyBpbXBseSA+PSB+MS4xIFRCL3MpCiAgICAicGVha3NfdGYiOiB7ImZwMTYiOiAxOTQuMCwgImJmMTYiOiAxOTQuMCwgImZwOCI6IDM4OS4wLCAiaW50OCI6IDM4OS4wLAogICAgICAgICAgICAgICAgICJmcDMyIjogNDguNywgInRmMzIiOiA0OC43fSwKICAgICJpbl9ieXRlcyI6IHsiZnAxNiI6IDIsICJiZjE2IjogMiwgImZwOCI6IDEsICJpbnQ4IjogMSwgImZwMzIiOiA0LCAidGYzMiI6IDR9LAogICAgIm91dF9ieXRlcyI6IHsiZnAxNiI6IDQsICJiZjE2IjogNCwgImZwOCI6IDQsICJpbnQ4IjogNCwgImZwMzIiOiA0LCAidGYzMiI6IDR9LCAgIyBmcDMyIGFjY3VtdWxhdGUKfQpFRkZfTE8sIEVGRl9ISSA9IDAuNjAsIDAuODgKQkFEX0JFTE9XID0gMC40NQpTTUFMTF9GTE9QUyA9IDRlOSAgIyBiZWxvdyB0aGlzLCBsYXVuY2gvdGFpbCBlZmZlY3RzIGRvbWluYXRlIGFuZCByb29mbGluZSBvdmVyZXN0aW1hdGVzCgpSRUNPUkQgPSB7ICAjIChNLE4sSykgLT4gKHN0b2NrX3RmLCBiZXN0X3RmKSBEZWMgMTAtMTEgdmVyaWZpZWQgcmVjb3JkLCBmcDE2CiAgICAoMTI4LCAyMDQ4LCAyMDQ4KTogKDMzLjQsIDUwLjgpLCAoMjU2LCAyMDQ4LCAyMDQ4KTogKDcyLjEsIDEwNS43KSwKICAgICg1MTIsIDIwNDgsIDIwNDgpOiAoMTA4LjQsIDE1MC43KSwgKDY0MCwgMjA0OCwgMjA0OCk6ICg3My4wLCAxMjMuMCksCiAgICAoNzY4LCAyMDQ4LCAyMDQ4KTogKDg1LjAsIDE0NC4xKSwgKDg5NiwgMjA0OCwgMjA0OCk6ICg4NS43LCAxNDAuNSksCiAgICAoMTAyNCwgMjA0OCwgMjA0OCk6ICg0NS42LCAxNTkuMiksICgzNzEyLCAyMDQ4LCAyMDQ4KTogKDcwLjMsIDE1MC43KSwKICAgICgxMjgsIDQwOTYsIDQwOTYpOiAoODMuNywgMTI1LjQpLCAoMjU2LCA0MDk2LCA0MDk2KTogKDg0LjAsIDE2NC4zKSwKICAgICg2NDAsIDQwOTYsIDQwOTYpOiAoODMuNCwgMTU0LjUpLCAoNzY4LCA0MDk2LCA0MDk2KTogKDg5LjUsIDE3MS42KSwKICAgICg4OTYsIDQwOTYsIDQwOTYpOiAoODguMCwgMTU0LjApLCAoMTAyNCwgNDA5NiwgNDA5Nik6ICg4My41LCAxNjMuNiksCiAgICAoMjA0OCwgNDA5NiwgNDA5Nik6ICgxNTcuMCwgMTU3LjApLAp9CgoKZGVmIHByZWRpY3QobSwgbiwgaywgZHR5cGU9ImZwMTYiKToKICAgIGZsb3BzID0gMi4wICogbSAqIG4gKiBrCiAgICBpYiwgb2IgPSBDQVJEWyJpbl9ieXRlcyJdW2R0eXBlXSwgQ0FSRFsib3V0X2J5dGVzIl1bZHR5cGVdCiAgICB0cmFmZmljID0gKG0gKiBrICsgayAqIG4pICogaWIgKyBtICogbiAqIG9iCiAgICB0X2NvbXB1dGUgPSBmbG9wcyAvIChDQVJEWyJwZWFrc190ZiJdW2R0eXBlXSAqIDFlMTIpCiAgICBpY19yZXNpZGVudCA9IHRyYWZmaWMgPD0gQ0FSRFsiaWNfbWIiXSAqIDFlNgogICAgYncgPSBDQVJEWyJpY19id19nYnMiXSBpZiBpY19yZXNpZGVudCBlbHNlIENBUkRbImJ3X2dicyJdCiAgICB0X21lbW9yeSA9IHRyYWZmaWMgLyAoYncgKiAxZTkpCiAgICByb29mX3RmID0gZmxvcHMgLyBtYXgodF9jb21wdXRlLCB0X21lbW9yeSkgLyAxZTEyCiAgICBib3VuZCA9ICJjb21wdXRlIiBpZiB0X2NvbXB1dGUgPj0gdF9tZW1vcnkgZWxzZSAoIm1lbW9yeS1JQyIgaWYgaWNfcmVzaWRlbnQgZWxzZSAibWVtb3J5LURSQU0iKQogICAgcmV0dXJuIHsicm9vZl90ZiI6IHJvb2ZfdGYsICJib3VuZCI6IGJvdW5kLAogICAgICAgICAgICAiYmFuZCI6IChFRkZfTE8gKiByb29mX3RmLCBFRkZfSEkgKiByb29mX3RmKSwKICAgICAgICAgICAgInRyYWZmaWNfbWIiOiB0cmFmZmljIC8gMWU2LCAic21hbGwiOiBmbG9wcyA8IFNNQUxMX0ZMT1BTfQoKCmRlZiBjbGFzc2lmeShtZWFzdXJlZF90Ziwgcm9vZl90Ziwgc21hbGw9RmFsc2UpOgogICAgciA9IG1lYXN1cmVkX3RmIC8gcm9vZl90ZgogICAgaWYgc21hbGw6CiAgICAgICAgcmV0dXJuIGYiU01BTEwgU0hBUEUgKHtyOi4yZn0gb2Ygcm9vZmxpbmUpIC0gcm9vZmxpbmUgb3ZlcmVzdGltYXRlcyBoZXJlOyBjbGFzc2lmeSBieSBkaXJlY3QgcHJvYmUsIG5vdCBwcmVkaWN0aW9uIgogICAgaWYgciA+PSBFRkZfTE86CiAgICAgICAgcmV0dXJuIGYiSEVBTFRIWSAoe3I6LjJmfSBvZiByb29mbGluZSkiCiAgICBpZiByID49IEJBRF9CRUxPVzoKICAgICAgICByZXR1cm4gZiJTVVNQRUNUICh7cjouMmZ9IG9mIHJvb2ZsaW5lIC0gYmVsb3cgdGhlIHdpbm5lciBiYW5kLCBhYm92ZSBiYWQtcGljayB0ZXJyaXRvcnkpIgogICAgcmV0dXJuIGYiQkFEIFBJQ0sgTElLRUxZICh7cjouMmZ9IG9mIHJvb2ZsaW5lKSIKCgpkZWYgbWFpbigpOgogICAgYXAgPSBhcmdwYXJzZS5Bcmd1bWVudFBhcnNlcihkZXNjcmlwdGlvbj0iUm9vZmxpbmUgcHJlZGljdGlvbiBmb3IgR0VNTSBzaGFwZXMgKGdmeDEyMDEpIikKICAgIGFwLmFkZF9hcmd1bWVudCgiLS1zaGFwZSIsIGhlbHA9Ik0sTixLIikKICAgIGFwLmFkZF9hcmd1bWVudCgiLS1kdHlwZSIsIGRlZmF1bHQ9ImZwMTYiLCBjaG9pY2VzPWxpc3QoQ0FSRFsicGVha3NfdGYiXSkpCiAgICBhcC5hZGRfYXJndW1lbnQoIi0tbWVhc3VyZWQiLCB0eXBlPWZsb2F0LCBkZWZhdWx0PU5vbmUsIGhlbHA9ImEgbWVhc3VyZWQgVEYgdG8gY2xhc3NpZnkiKQogICAgYXAuYWRkX2FyZ3VtZW50KCItLWNhbGlicmF0ZSIsIGFjdGlvbj0ic3RvcmVfdHJ1ZSIpCiAgICBhID0gYXAucGFyc2VfYXJncygpCiAgICBpZiBhLmNhbGlicmF0ZToKICAgICAgICBwcmludCgic2hhcGUgICAgICAgICAgICAgICAgcm9vZiAgICBzdG9jayAgc3RvY2svcm9vZiAgIGJlc3QgIGJlc3Qvcm9vZiIpCiAgICAgICAgb2sgPSBUcnVlCiAgICAgICAgZm9yIChtLCBuLCBrKSwgKHN0b2NrLCBiZXN0KSBpbiBzb3J0ZWQoUkVDT1JELml0ZW1zKCkpOgogICAgICAgICAgICBwID0gcHJlZGljdChtLCBuLCBrKQogICAgICAgICAgICBzciwgYnIgPSBzdG9jayAvIHBbInJvb2ZfdGYiXSwgYmVzdCAvIHBbInJvb2ZfdGYiXQogICAgICAgICAgICBmbGFnID0gIiIKICAgICAgICAgICAgaWYgcFsic21hbGwiXToKICAgICAgICAgICAgICAgIGZsYWcgPSAiICAoc21hbGwgc2hhcGUgLSBjYXZlYXQsIG5vdCBzY29yZWQpIjsgc3IgPSBiciA9IC0xCiAgICAgICAgICAgIGVsaWYgbm90IChFRkZfTE8gPD0gYnIgPD0gMC45NSk6CiAgICAgICAgICAgICAgICBmbGFnID0gIiAgPC0gd2lubmVyIG91dHNpZGUgZXhwZWN0ZWQgYmFuZCI7IG9rID0gRmFsc2UKICAgICAgICAgICAgZWxpZiBzciA+PSBFRkZfTE8gYW5kIChtLCBuLCBrKSAhPSAoMjA0OCwgNDA5NiwgNDA5Nik6CiAgICAgICAgICAgICAgICBmbGFnICs9ICIgIDwtIHN0b2NrIGluc2lkZSB3aW5uZXIgYmFuZCAocmVjb3JkIHNheXMgYmFkKSI7IG9rID0gRmFsc2UKICAgICAgICAgICAgcHJpbnQoZiJNe206PDV9IE57bjo8NX0gS3trOjw1fSB7cFsncm9vZl90ZiddOjYuMWZ9ICB7c3RvY2s6Ni4xZn0gICB7c3I6LjJmfSAgICAgIHtiZXN0OjYuMWZ9ICAge2JyOi4yZn17ZmxhZ30iKQogICAgICAgIHByaW50KCJDQUxJQlJBVElPTjoiLCAibW9kZWwgYnJhY2tldHMgdGhlIHJlY29yZCIgaWYgb2sgZWxzZSAic2VlIGZsYWdzIGFib3ZlIikKICAgICAgICByZXR1cm4gMCBpZiBvayBlbHNlIDEKICAgIGlmIG5vdCBhLnNoYXBlOgogICAgICAgIGFwLmVycm9yKCItLXNoYXBlIE0sTixLIG9yIC0tY2FsaWJyYXRlIHJlcXVpcmVkIikKICAgIHRyeToKICAgICAgICBtLCBuLCBrID0gKGludCh4KSBmb3IgeCBpbiBhLnNoYXBlLnNwbGl0KCIsIikpCiAgICBleGNlcHQgRXhjZXB0aW9uOgogICAgICAgIHByaW50KGYiYmFkIHNoYXBlOiB7YS5zaGFwZSFyfSIsIGZpbGU9c3lzLnN0ZGVycik7IHJldHVybiAxCiAgICBwID0gcHJlZGljdChtLCBuLCBrLCBhLmR0eXBlKQogICAgcHJpbnQoZiJTSEFQRSBNPXttfSBOPXtufSBLPXtrfSAgZHR5cGU9e2EuZHR5cGV9ICAoZ2Z4MTIwMSkiKQogICAgcHJpbnQoZiIgIHJvb2ZsaW5lOiB7cFsncm9vZl90ZiddOi4xZn0gVEYgICh7cFsnYm91bmQnXX0tYm91bmQsIG1pbiB0cmFmZmljIHtwWyd0cmFmZmljX21iJ106LjFmfSBNQikiKQogICAgcHJpbnQoZiIgIGEgZ29vZCBwaWNrIHNob3VsZCBicmluZzoge3BbJ2JhbmQnXVswXTouMWZ9IC0ge3BbJ2JhbmQnXVsxXTouMWZ9IFRGIikKICAgIGlmIGEubWVhc3VyZWQgaXMgbm90IE5vbmU6CiAgICAgICAgcHJpbnQoZiIgIG1lYXN1cmVkIHthLm1lYXN1cmVkfSBURiAtPiB7Y2xhc3NpZnkoYS5tZWFzdXJlZCwgcFsncm9vZl90ZiddLCBwWydzbWFsbCddKX0iKQogICAgZWxzZToKICAgICAgICBwcmludCgiICBubyBtZWFzdXJlbWVudCBnaXZlbiAtIHBhc3MgLS1tZWFzdXJlZCBURiB0byBjbGFzc2lmeSBhIHBpY2ssIG9yIGxldCB0aGUgc2Nhbm5lciBtZWFzdXJlIGl0IikKICAgIHJldHVybiAwCgoKaWYgX19uYW1lX18gPT0gIl9fbWFpbl9fIjoKICAgIHN5cy5leGl0KG1haW4oKSkK'))
sys.path.insert(0, D)
import gemm_predict as gp

TOOL = "/home/user/joe-link/gap-probe/proof1201"
SIDE = "/home/user/hipblaslt-override/library"
def once(m, n, k, override):
    env = dict(os.environ)
    if override: env["HIPBLASLT_TENSILE_LIBPATH"] = SIDE
    else: env.pop("HIPBLASLT_TENSILE_LIBPATH", None)
    try:
        p = subprocess.run([TOOL, str(m), str(n), str(k)], capture_output=True, text=True, env=env, timeout=300)
    except subprocess.TimeoutExpired:
        return None, None
    out = p.stdout + p.stderr
    mid = re.search(r"defaultId=([0-9a-fA-F]+)", out); mtf = re.search(r"defaultTF=([0-9.]+)", out)
    return (mid.group(1).lower()[:8] if mid else None, float(mtf.group(1)) if mtf else None)

def med3(m, n, k, override):
    xs = []
    for _ in range(3):
        _, t = once(m, n, k, override)
        if t: xs.append(t)
    return round(statistics.median(xs), 2) if xs else None

MS = [128, 256, 512, 768, 1024, 2048, 3712, 4096]
NS = [2048, 4096]; KS = [2048, 4096]
results = {}
suspects = []
for m in MS:
    for n in NS:
        for k in KS:
            tf = med3(m, n, k, False)
            pred = gp.predict(m, n, k)
            cls = gp.classify(tf, pred["roof_tf"], pred["small"]) if tf else "PROBE FAILED"
            key = f"{m}x{n}x{k}"
            results[key] = {"stock_tf": tf, "roof_tf": round(pred["roof_tf"], 1),
                            "bound": pred["bound"], "class": cls}
            tag = cls.split(" (")[0]
            print(f"SCAN {key} stock={tf} roof={pred['roof_tf']:.0f} -> {tag}", flush=True)
            if tag in ("SUSPECT", "BAD PICK LIKELY"):
                suspects.append((m, n, k))
print(f"SUSPECTS: {len(suspects)}", flush=True)
for (m, n, k) in suspects:
    key = f"{m}x{n}x{k}"
    otf = med3(m, n, k, True)
    stf = results[key]["stock_tf"]
    gain = round(otf / stf, 2) if (otf and stf) else None
    results[key]["override_tf"] = otf
    results[key]["override_gain"] = gain
    print(f"REPROBE {key} stock={stf} override={otf} gain={gain}", flush=True)
with open(os.path.join(D, "scanner-results.json"), "w") as f:
    json.dump(results, f, indent=1)
healthy = sum(1 for v in results.values() if v["class"].startswith("HEALTHY"))
small = sum(1 for v in results.values() if v["class"].startswith("SMALL"))
print(f"SCANNER DONE: {len(results)} shapes, healthy={healthy} small={small} suspects={len(suspects)}", flush=True)
print("Q-tip left DOWN (session rule). SCANNER END", flush=True)
