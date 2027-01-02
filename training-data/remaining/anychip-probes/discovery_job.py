#!/usr/bin/env python3
"""Discovery for AnyChip Vulkan batch A: probe the PC's Vulkan/toolchain
state via one small Joe Link job. Submits exactly once; checks idle first."""
import json
import subprocess
import sys
import time

PROXY = subprocess.run(['bash', '-c', 'echo "${HTTPS_PROXY%:*}:3130"'],
                       capture_output=True, text=True).stdout.strip()
BASE = "http://<tailscale-ip>:8799"

CODE = r'''
import ctypes, json, os, shutil, struct, sys
print("PY " + sys.version.replace("\n", " "), flush=True)
try:
    import numpy
    print("NUMPY " + numpy.__version__, flush=True)
except Exception as e:
    print("NUMPY MISSING " + repr(e), flush=True)
for tool in ("glslangValidator", "glslangValidator.exe", "glslc", "glslc.exe",
             "vulkaninfo", "vulkaninfo.exe", "clang", "gcc", "cl"):
    print("WHICH " + tool + " -> " + str(shutil.which(tool)), flush=True)
print("VULKAN_SDK " + str(os.environ.get("VULKAN_SDK")), flush=True)
for p in (r"C:\VulkanSDK", r"C:\Windows\System32\vulkan-1.dll"):
    print("EXISTS " + p + " -> " + str(os.path.exists(p)), flush=True)
    if os.path.isdir(p):
        print("DIR " + p + " " + json.dumps(os.listdir(p)[:20]), flush=True)
try:
    vk = ctypes.WinDLL("vulkan-1.dll")
    print("VK_LOADER loaded", flush=True)
    ver = ctypes.c_uint32(0)
    fn = vk.vkEnumerateInstanceVersion
    fn.restype = ctypes.c_int
    fn.argtypes = [ctypes.POINTER(ctypes.c_uint32)]
    rc = fn(ctypes.byref(ver))
    v = ver.value
    print("VK_INSTANCE_VERSION rc=%d api=%d.%d.%d" % (rc, (v >> 22) & 0x3FF, (v >> 12) & 0x3FF, v & 0xFFF), flush=True)
except Exception as e:
    print("VK_LOADER FAIL " + repr(e), flush=True)
for root in (r"D:\models", r"D:\models\llm"):
    try:
        entries = []
        for name in sorted(os.listdir(root)):
            fp = os.path.join(root, name)
            entries.append([name, os.path.getsize(fp) if os.path.isfile(fp) else -1])
        print("MODELS " + root + " " + json.dumps(entries), flush=True)
    except Exception as e:
        print("MODELS " + root + " FAIL " + repr(e), flush=True)
print("=== ANYCHIP VULKAN DISCOVERY DONE (status=done) ===", flush=True)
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
print('STATUS_BEFORE', json.dumps({k: st.get(k) for k in ('current_job', 'queue', 'version')}) if st else None)
if not st or st.get('current_job'):
    print('AGENT_NOT_IDLE_ABORT')
    sys.exit(1)

r = curl(['-X', 'POST', BASE + '/jobs', '-H', 'Content-Type: application/json',
          '-d', json.dumps({'name': 'anychip-vulkan-discovery', 'code': CODE, 'timeout_s': 120})])
try:
    jid = json.loads(r).get('id')
except Exception:
    jid = None
print('SUBMIT', r[:200])
if not jid:
    print('SUBMIT_FAILED')
    sys.exit(1)

final = None
deadline = time.time() + 150
while time.time() < deadline:
    final = get(f'/jobs/{jid}')
    if final and final.get('state') in ('done', 'failed', 'killed', 'dead'):
        break
    time.sleep(2)
print('FINAL_STATE', final.get('state') if final else None, 'EXIT', final.get('exit_code') if final else None)
print('JOB_OUTPUT:')
print((final or {}).get('output_tail') or '')
