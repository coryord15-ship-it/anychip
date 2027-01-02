#!/usr/bin/env python3
# rocJPEG/rocDecode job 07a: dump the exact struct layouts + sample decode
# setup needed to write the grade caller (RocJpegImage, RocJpegDecodeParams,
# crop/output fields, sample lines around GetImageInfo..Decode, save utils).
import os, subprocess
try: os.nice(10)
except Exception: pass
def out(s=""): print(s, flush=True)
def hb(s): print(f"[hb] {s}", flush=True)
def run(cmd, timeout=120):
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, executable="/bin/bash")
        return r.returncode, ((r.stdout or "") + (r.stderr or "")).strip()
    except Exception as ex:
        return -9, f"ERR {ex}"
H = "~/rocjpeg-install/include/rocjpeg/rocjpeg.h"
hb("structs from header")
rc, o = run(f"grep -n 'typedef struct' {H}; echo ---; sed -n '330,430p' {H}")
out(o)
hb("sample decode setup lines 100-200")
rc, o = run("sed -n '100,200p' ~/src/rocJPEG/samples/jpegDecode/jpegdecode.cpp")
out(o)
hb("sample utils save path")
rc, o = run("grep -nE 'Save|Write|ofstream|\\.raw|\\.bmp|\\.png' ~/src/rocJPEG/samples/rocjpeg_samples_utils.h | head -12; grep -nE 'output_format|crop|region' ~/src/rocJPEG/samples/jpegDecode/jpegdecode.cpp | head -12")
out(o)
out("[done] rocjpeg-07a-apidump")
