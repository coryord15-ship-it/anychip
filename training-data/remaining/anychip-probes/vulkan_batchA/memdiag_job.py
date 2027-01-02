#!/usr/bin/env python3
"""Diagnostic: enumerate Vulkan memory types/heaps on the 9070 XT and
report which type the batch harness's rule picks for a storage buffer."""
import json
import subprocess
import sys
import time

PROXY = subprocess.run(['bash', '-c', 'echo "${HTTPS_PROXY%:*}:3130"'],
                       capture_output=True, text=True).stdout.strip()
BASE = "http://<tailscale-ip>:8799"

CODE = r'''
import ctypes
vk = ctypes.WinDLL("vulkan-1.dll")
class AppInfo(ctypes.Structure):
    _fields_ = [("sType", ctypes.c_int32), ("pNext", ctypes.c_void_p),
                ("pApplicationName", ctypes.c_char_p), ("applicationVersion", ctypes.c_uint32),
                ("pEngineName", ctypes.c_char_p), ("engineVersion", ctypes.c_uint32),
                ("apiVersion", ctypes.c_uint32)]
class InstCI(ctypes.Structure):
    _fields_ = [("sType", ctypes.c_int32), ("pNext", ctypes.c_void_p),
                ("flags", ctypes.c_uint32), ("pApplicationInfo", ctypes.c_void_p),
                ("enabledLayerCount", ctypes.c_uint32), ("ppEnabledLayerNames", ctypes.c_void_p),
                ("enabledExtensionCount", ctypes.c_uint32), ("ppEnabledExtensionNames", ctypes.c_void_p)]
app = AppInfo(0, None, b"memdiag", 0, b"memdiag", 0, (1 << 22) | (2 << 12))
ici = InstCI(1, None, 0, ctypes.cast(ctypes.byref(app), ctypes.c_void_p), 0, None, 0, None)
inst = ctypes.c_void_p()
vk.vkCreateInstance(ctypes.byref(ici), None, ctypes.byref(inst))
count = ctypes.c_uint32(0)
vk.vkEnumeratePhysicalDevices(inst, ctypes.byref(count), None)
devs = (ctypes.c_void_p * count.value)()
vk.vkEnumeratePhysicalDevices(inst, ctypes.byref(count), ctypes.cast(devs, ctypes.c_void_p))
FLAG = {0x1: "DEVICE_LOCAL", 0x2: "HOST_VISIBLE", 0x4: "HOST_COHERENT",
        0x8: "HOST_CACHED", 0x10: "LAZILY_ALLOCATED"}
for di in range(count.value):
    props = ctypes.create_string_buffer(1024)
    vk.vkGetPhysicalDeviceProperties(devs[di], props)
    name = props[20:276].split(b"\x00")[0].decode("utf-8", "replace")
    print(f"DEVICE {di}: {name}", flush=True)
    if "9070" not in name:
        continue
    mp = ctypes.create_string_buffer(1024)
    vk.vkGetPhysicalDeviceMemoryProperties(devs[di], mp)
    ntypes = int.from_bytes(mp[0:4], "little")
    nheaps = int.from_bytes(mp[260:264], "little")
    for h in range(nheaps):
        off = 264 + 16 * h
        size = int.from_bytes(mp[off:off + 8], "little")
        hflags = int.from_bytes(mp[off + 8:off + 12], "little")
        print(f"  HEAP {h}: {size / 2**30:.2f} GiB flags={hflags} "
              f"({'DEVICE_LOCAL' if hflags & 1 else 'host'})", flush=True)
    for i in range(ntypes):
        off = 4 + 8 * i
        pflags = int.from_bytes(mp[off:off + 4], "little")
        heap = int.from_bytes(mp[off + 4:off + 8], "little")
        names = "|".join(v for b, v in FLAG.items() if pflags & b) or "none"
        print(f"  TYPE {i}: heap {heap} flags {pflags} [{names}]", flush=True)
print("=== MEMDIAG DONE (status=done) ===", flush=True)
'''


def curl(args, timeout=25):
    return subprocess.run(['curl', '-s', '-x', PROXY, '--max-time', str(timeout)] + args,
                          capture_output=True, text=True).stdout


def get(path):
    try:
        return json.loads(curl([BASE + path]))
    except Exception:
        return None


st = get('/status')
if not st or st.get('current_job'):
    print('AGENT_NOT_IDLE_ABORT')
    sys.exit(1)
r = curl(['-X', 'POST', BASE + '/jobs', '-H', 'Content-Type: application/json',
          '-d', json.dumps({'name': 'anychip-vulkan-memdiag', 'code': CODE, 'timeout_s': 120})])
jid = json.loads(r).get('id')
print('SUBMIT', r[:160])
final = None
deadline = time.time() + 150
while time.time() < deadline:
    final = get(f'/jobs/{jid}')
    if final and final.get('state') in ('done', 'failed', 'killed', 'dead'):
        break
    time.sleep(2)
print('FINAL_STATE', final.get('state') if final else None, 'EXIT', final.get('exit_code') if final else None)
print((final or {}).get('output_tail') or '')
