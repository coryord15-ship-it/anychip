# n7-recon2.py -- compact: newest 3 releases only.
import json
import sys
import urllib.request

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

API = ("https://api.github.com/repos/lemonade-sdk"
       "/llamacpp-rocm/releases?per_page=5")


def http_json(url, timeout=30):
    req = urllib.request.Request(
        url, headers={"User-Agent": "joe-link-n7"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


rels = http_json(API)
for rel in rels[:3]:
    names = [a.get("name") for a in rel.get("assets", [])]
    zips = [n for n in names if n and n.endswith(
        "-windows-rocm-gfx120X-x64.zip")]
    print(f"tag={rel.get('tag_name')} "
          f"published={rel.get('published_at')} "
          f"zip={zips} "
          f"checksums={'checksums.txt' in names}",
          flush=True)
print("NEWEST TAG:", rels[0].get("tag_name"), flush=True)
print("N7 RECON2 DONE", flush=True)
