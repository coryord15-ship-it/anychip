import time
print("sleeper started", flush=True)
time.sleep(120)
print("sleeper finished - SHOULD NOT PRINT IF KILLED", flush=True)
