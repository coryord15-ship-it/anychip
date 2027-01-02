import time
for i in range(30):
    print(f"[hb] probe tick {i}", flush=True)
    time.sleep(1)
print("PROBE_DONE_MARKER")
