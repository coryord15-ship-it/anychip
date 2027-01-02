#!/usr/bin/env python3
import os, subprocess
os.nice(10)

def sh(cmd):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    return (r.stdout + r.stderr).strip()

print("=== rpc-dual bin (full) ===")
print(sh("ls ~/src/llama.cpp/build-hip-rpc-dual/bin/"))
print("=== rpc-dual llama launcher? ===")
print(sh("LD_LIBRARY_PATH=~/src/llama.cpp/build-hip-rpc-dual/bin "
         "~/src/llama.cpp/build-hip-rpc-dual/bin/llama --help "
         "2>&1 | head -20"))
print("=== gfx1010 build bin ===")
print(sh("ls ~/src/llama.cpp/build-hip-gfx1010/bin/ 2>/dev/null "
         "| grep -vE '^lib' | head -20"))
print("=== done ===")
