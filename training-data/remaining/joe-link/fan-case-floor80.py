import glob, os, subprocess, sys, time

# Cory's final fan order, Dec 23 2026: all motherboard headers at AT LEAST 80%.
# Floor semantics: any NCT6799 channel below 204 goes UP to 204 (manual mode).
# Any channel already >= 204 (e.g. 255) is left exactly as it is.

def find_node():
    for d in glob.glob("/sys/class/hwmon/hwmon*"):
        try:
            name = open(os.path.join(d, "name")).read().strip()
        except OSError:
            continue
        if name.startswith("nct67"):
            return d
    return None

node = find_node()
if node is None:
    subprocess.run(["modprobe", "nct6775"], capture_output=True)
    node = find_node()
print("hwmon node:", node)
if node is None:
    print("ERROR: NCT hwmon node not found")
    sys.exit(1)

def read(attr):
    p = os.path.join(node, attr)
    if not os.path.exists(p):
        return "?"
    try:
        return open(p).read().strip()
    except OSError as e:
        return f"<{e.strerror}>"

def write(attr, val):
    with open(os.path.join(node, attr), "w") as f:
        f.write(str(val))

channels = [1, 2, 3, 4, 5, 7]
FLOOR = 204

print("=== BEFORE ===")
before = {}
for ch in channels:
    v = read(f"pwm{ch}")
    before[ch] = v
    print(f"pwm{ch}={v} enable={read(f'pwm{ch}_enable')} tach={read(f'fan{ch}_input')}")

print("=== APPLY FLOOR 204 (80%) ===")
for ch in channels:
    try:
        v = int(before[ch])
    except (TypeError, ValueError):
        v = -1
    if v < FLOOR:
        if os.path.exists(os.path.join(node, f"pwm{ch}_enable")):
            write(f"pwm{ch}_enable", 1)
        write(f"pwm{ch}", FLOOR)
        print(f"pwm{ch}: {before[ch]} -> raised to {FLOOR}")
    else:
        print(f"pwm{ch}: {v} already >= {FLOOR}, left as-is")

time.sleep(2)
print("=== AFTER (readback) ===")
ok = True
for ch in channels:
    val = read(f"pwm{ch}")
    print(f"pwm{ch}={val} enable={read(f'pwm{ch}_enable')} tach={read(f'fan{ch}_input')}")
    try:
        if int(val) < FLOOR:
            ok = False
    except (TypeError, ValueError):
        ok = False
print("ALL_CHANNELS_AT_OR_ABOVE_204:", ok)

print("=== LABELS (pump-header hunt) ===")
found_label = False
for f in sorted(os.listdir(node)):
    if "label" in f:
        print(f, "=", read(f))
        found_label = True
if not found_label:
    print("no *_label files on this hwmon node")
try:
    out = subprocess.run(["sensors"], capture_output=True, text=True, timeout=15).stdout
    print("--- sensors output ---")
    print(out)
except Exception as e:
    print("sensors unavailable:", e)
