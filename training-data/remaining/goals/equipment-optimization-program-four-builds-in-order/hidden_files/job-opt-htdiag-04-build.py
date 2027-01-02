#!/usr/bin/env python3
import os, subprocess
os.environ.setdefault("OMP_NUM_THREADS","8")
try: os.nice(10)
except: pass
def out(s=""): print(s, flush=True)
def hb(s): print(f"[hb] {s}", flush=True)
def run(cmd, timeout=900):
    try:
        r=subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, executable="/bin/bash")
        return r.returncode, (r.stdout or "")+(r.stderr or "")
    except Exception as ex: return -9, f"ERR {ex}"
LOG="~/htdiag-build.log"
hb("configure (same flags as sweep job 28 + compile_commands export)")
rc,o=run(f"rm -rf ~/htdiag-build; : > {LOG}; cmake -S ~/src/rocm-libraries/projects/hiptensor -B ~/htdiag-build -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=~/htdiag-install -DGPU_TARGETS='gfx1010;gfx1201;gfx1036' -DAMDGPU_TARGETS='gfx1010;gfx1201;gfx1036' -DCMAKE_CXX_COMPILER=/opt/rocm/bin/hipcc -DCMAKE_C_COMPILER=/opt/rocm/lib/llvm/bin/clang -DBUILD_TESTING=OFF -DHIPTENSOR_BUILD_TESTS=OFF -DHIPTENSOR_BUILD_SAMPLES=OFF -DCMAKE_EXPORT_COMPILE_COMMANDS=ON >> {LOG} 2>&1; echo CFG_RC=$?; grep -i -E 'composable|ck' {LOG} | head -10; tail -3 {LOG}", timeout=1200)
out(o[-2500:])
hb("build until failure")
rc,o=run(f"nice -n 10 cmake --build ~/htdiag-build -j8 >> {LOG} 2>&1; echo BUILD_RC=$?", timeout=3300)
out(o[-300:])
hb("first error verbatim + context")
rc,o=run(f"grep -n -m1 'error:' {LOG}; echo ===CTX===; n=$(grep -n -m1 'error:' {LOG} | cut -d: -f1); if [ -n \"$n\" ]; then sed -n \"$((n>25?n-25:1)),$((n+3))p\" {LOG}; fi")
out(o[-4500:])
hb("failing TU compile command from compile_commands.json (include paths = which CK)")
rc,o=run("python3 - <<'PY'\nimport json,re\nlog=open('~/htdiag-build.log').read()\nm=re.search(r'In file included from ([^:\\n]+)', log)\ncc=json.load(open('~/htdiag-build/compile_commands.json'))\nprint('total TUs:', len(cc))\nfor e in cc[:400]:\n    if 'amd_buffer_addressing' in e['command'] or (m and m.group(1).split('/')[-1] in e['command']):\n        print('TU:', e['file'])\n        print('CMD:', e['command'][:1500])\n        break\nelse:\n    e=cc[0]; print('TU(first):', e['file']); print('CMD:', e['command'][:1500])\nincs=sorted(set(re.findall(r'-I\\s*(\\S*ck\\S*)|-I\\s*(\\S*composable\\S*)', cc[0]['command'])))\nprint('CK-ish -I in first TU:', incs[:6])\nallck=sorted(set(x for e in cc for pair in re.findall(r'-I\\s*(\\S+)', e['command']) if 'ck' in x or 'composable' in x))\nprint('all CK-ish include dirs:', allck[:10])\nPY")
out(o[-3500:])
out("[done] htdiag-build")
