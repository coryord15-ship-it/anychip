#!/usr/bin/env python3
# rocJPEG/rocDecode job 09: rocDecode API + sample recon for the probe/grade.
# Dumps: code objects, RocDecoderCreateInfo + codec/chroma enums, create/destroy
# signatures, and the videoDecode sample's CLI + output behavior.
import os, subprocess
try: os.nice(10)
except Exception: pass
def out(s=""): print(s, flush=True)
def hb(s): print(f"[hb] {s}", flush=True)
def run(cmd, timeout=180):
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, executable="/bin/bash")
        return r.returncode, ((r.stdout or "") + (r.stderr or "")).strip()
    except Exception as ex:
        return -9, f"ERR {ex}"
PFX = "~/rocdecode-install"
hb("code objects in librocdecode.so")
rc, o = run(f"/opt/rocm/bin/roc-obj-ls {PFX}/lib/librocdecode.so.1.7.0 2>/dev/null | head -10")
out(o)
hb("create-info struct + enums")
rc, o = run("grep -n 'RocDecoderCreateInfo' " + PFX + "/include/rocdecode/rocdecode.h | head -4; grep -n 'rocDecVideoCodec_H264\\|rocDecVideoChromaFormat_420\\|rocDecVideoSurfaceFormat_NV12' " + PFX + "/include/rocdecode/rocdecode.h | head -8")
out(o)
rc, o = run(f"s=$(grep -n 'RocDecoderCreateInfo' {PFX}/include/rocdecode/rocdecode.h | tail -1 | cut -d: -f1); echo struct_end_line=$s; sed -n \"$((s-45)),$((s))p\" {PFX}/include/rocdecode/rocdecode.h")
out(o)
hb("create/destroy/decode signatures")
rc, o = run(f"grep -nE 'rocDec(CreateDecoder|DestroyDecoder|DecodeFrame|GetVideoFrame|CreateVideoParser)' {PFX}/include/rocdecode/rocdecode.h | head -10")
out(o)
hb("videoDecode sample CLI + output")
rc, o = run("ls ~/src/rocDecode/samples/videoDecode/; grep -nE '\"-[a-z]\"|argv|output|device_id|DumpVideo|WriteFrame|\\.yuv|raw' ~/src/rocDecode/samples/videoDecode/videodecode.cpp | head -30")
out(o)
rc, o = run("grep -nE 'find_package|target_link' ~/src/rocDecode/samples/videoDecode/CMakeLists.txt | head -12; ffprobe -v error -select_streams v:0 -show_entries stream=codec_name,width,height,nb_frames,r_frame_rate -of csv ~/src/rocDecode/data/videos/AMD_driving_virtual_20-H264.mp4 2>&1 | head -4")
out(o)
out("[done] rocjpeg-09-decprobe-recon")
