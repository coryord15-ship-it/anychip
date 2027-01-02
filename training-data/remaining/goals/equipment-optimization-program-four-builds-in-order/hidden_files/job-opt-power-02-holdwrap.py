#!/usr/bin/env python3
# opt-power-02-holdwrap: HOLD wrap-up (Cory's order Dec 14 12:24 PM).
# Reads only (cmdline + device ids for the record) + phase-JSON note flips.
# NO sysfs writes, NO GPU work, NO setting changes.
import json, glob, os

print("CMDLINE:", open("/proc/cmdline").read().strip(), flush=True)
for devdir in sorted(glob.glob("/sys/class/drm/card[0-9]*/device")):
    def rd(p):
        try: return open(p).read().strip()
        except Exception: return ""
    print("DEV", devdir, "vendor=", rd(devdir + "/vendor"), "device=", rd(devdir + "/device"), flush=True)
print("CAP_NOW:", open("/sys/class/drm/card1/device/hwmon/hwmon7/power1_cap").read().strip(), flush=True)

HOLD = "HELD Dec 14, 2026 (Cory's order, 12:24 PM): power series paused - 'I'm not home to fix anything.' No setting touched; resumes only when Cory is home AND says go."

def load(path):
    d = json.load(open(path))
    return d, (d if isinstance(d, list) else d.get("items", []))

def save(path, d):
    json.dump(d, open(path, "w"), indent=1)

POWER = "~/joe-link/opt-power-phases.json"
PLAN = "~/joe-link/opt-plan-phases.json"

d, items = load(POWER)
print("POWER items before:", [(i.get("state")) for i in items], flush=True)
if items:
    items[0]["state"] = "done"
    items[0]["note"] = ("Recon complete (job opt-power-01): 9070 XT = /sys/class/drm/card1/device (device 0x7550), hwmon7. "
                        "pp_od_clk_voltage ABSENT on this box (OD locked - no such file). power1_cap WRITABLE via sudo: stock 340 W, range 238-340 W (down only). "
                        "Stock restore point recorded in record-build6-power-profile.md. " + HOLD)
    for i in range(1, len(items)):
        items[i]["note"] = HOLD
save(POWER, d)
print("POWER items after:", [(i.get("state")) for i in items], flush=True)

d, items = load(PLAN)
print("PLAN items before:", [(i.get("state")) for i in items], flush=True)
if len(items) > 6:
    items[6]["state"] = "pending"
    items[6]["note"] = HOLD + " Recon (step 1 of 8) is done; steps 2-8 not run."
save(PLAN, d)
print("PLAN items after:", [(i.get("state")) for i in items], flush=True)
print("HOLDWRAP_DONE", flush=True)
