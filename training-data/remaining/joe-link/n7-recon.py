# n7-recon.py -- N7 step 1: check the Lemonade
# llamacpp-rocm releases for a b1392 build. List the
# newest releases with tags, publish times and asset
# names so the b1392 question is settled from the
# release page data itself. Read-only. ASCII only.
import json
import sys
import urllib.request

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

API = ("https://api.github.com/repos/lemonade-sdk"
       "/llamacpp-rocm/releases?per_page=10")


def http_json(url, timeout=30):
    req = urllib.request.Request(
        url, headers={"User-Agent": "joe-link-n7"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


try:
    rels = http_json(API)
except Exception as e:
    print("API FAILED:", e, flush=True)
    print("N7 RECON DONE", flush=True)
    sys.exit(0)

print(f"releases returned: {len(rels)}", flush=True)
for rel in rels:
    tag = rel.get("tag_name")
    name = rel.get("name")
    pub = rel.get("published_at")
    assets = rel.get("assets", [])
    names = [a.get("name") for a in assets]
    zips = [n for n in names
            if n and n.endswith(
                "-windows-rocm-gfx120X-x64.zip")]
    print(f"--- tag={tag} name={name} published={pub}",
          flush=True)
    print(f"    gfx120X zip assets: {zips}", flush=True)
    print(f"    checksums.txt present: "
          f"{'checksums.txt' in names}", flush=True)
    print(f"    all assets: {names}", flush=True)

tags = " ".join((r.get("tag_name") or "")
                + " " + (r.get("name") or "")
                for r in rels)
print("B1392 MENTIONED:", "1392" in tags, flush=True)
print("N7 RECON DONE", flush=True)
