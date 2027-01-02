import glob, os, subprocess, sys, time

# Find the NCT6799 hwmon node (driver nct6775 / chip name nct6799)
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

print("=== BEFORE ===")
for ch in channels:
    print(f"pwm{ch}={read(f'pwm{ch}')} enable={read(f'pwm{ch}_enable')} tach={read(f'fan{ch}_input')}")

print("=== SET manual + pwm=255 (100%) ===")
for ch in channels:
    if os.path.exists(os.path.join(node, f"pwm{ch}_enable")):
        write(f"pwm{ch}_enable", 1)
    write(f"pwm{ch}", 255)

time.sleep(2)
print("=== AFTER (readback) ===")
ok = True
for ch in channels:
    val = read(f"pwm{ch}")
    print(f"pwm{ch}={val} enable={read(f'pwm{ch}_enable')} tach={read(f'fan{ch}_input')}")
    if val != "255":
        ok = False
print("ALL_CHANNELS_AT_255:", ok)
