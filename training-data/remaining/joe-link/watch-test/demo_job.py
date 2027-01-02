import time
print("demo starting", flush=True)
for i in range(1, 7):
    print(f"PROGRESS label=shapes done={i} total=6 value={3.9 + i*0.05:.2f}TF", flush=True)
    print(f"working shape {i}", flush=True)
    if i >= 3:
        print(f"PROGRESS label=kernels done={i-2} total=14", flush=True)
    time.sleep(3)
print("demo done", flush=True)
