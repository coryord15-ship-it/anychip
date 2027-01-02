import urllib.request, json, time
def get(u, t=20):
    with urllib.request.urlopen(u, timeout=t) as r: return r.read().decode("utf-8","replace")
for i in range(30):
    try:
        w=get("http://127.0.0.1:8799/watch"); break
    except Exception as e:
        print("watch wait", e); time.sleep(10)
print("WATCH_HAS_QTIP", "Q-TIP 2026 TESTS" in w, "WATCH_HAS_VULKAN", "VULKAN COMPARISON" in w, "LEN", len(w))
try:
    o=get("http://127.0.0.1:8799/opt/qtip"); d=json.loads(o); print("OPT_QTIP_HEADLINE", d.get("headline","")[:100]); print("OPT_QTIP_ITEMS", len(d.get("items",[])))
except Exception as e: print("OPT_QTIP_ERR", e)
try:
    o=get("http://127.0.0.1:8799/opt/vulkan"); print("OPT_VULKAN_STILL", o[:120])
except Exception as e: print("OPT_VULKAN_ERR (expected if route removed)", type(e).__name__, str(e)[:120])
print("[done] qtip-verifytab")
