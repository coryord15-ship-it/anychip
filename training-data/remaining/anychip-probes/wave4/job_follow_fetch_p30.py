import threading, time, os
_stop=False
def hb():
    t0=time.time()
    while not _stop:
        time.sleep(20); print(f"[hb {int(time.time()-t0)}s]", flush=True)
threading.Thread(target=hb, daemon=True).start()
print(open(os.path.expanduser('~/wave4-results-follow-p30/results.jsonl')).read(), flush=True)
print("FETCH DONE", flush=True)
_stop=True
