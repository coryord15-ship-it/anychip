import time

print("watch demo starting -- keep the /watch page open", flush=True)
for i in range(1, 21):
    print("PROGRESS label=demo done=%d total=20 value=%d%%"
          % (i, i * 5), flush=True)
    if i % 2 == 0:
        print("PROGRESS label=second-bar done=%d total=10"
              % (i // 2), flush=True)
    print("tick %d of 20" % i, flush=True)
    time.sleep(3)
print("PROGRESS label=demo done=20 total=20 value=100%", flush=True)
print("demo complete", flush=True)
