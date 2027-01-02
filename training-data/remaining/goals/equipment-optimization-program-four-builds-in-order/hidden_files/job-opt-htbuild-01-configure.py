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
LOG="~/htbuild-configure.log"
hb("baseline: stock libhiptensor hash (for end-of-task untouched check)")
rc,o=run("sha256sum /opt/rocm/lib/libhiptensor.so.0.1.70204 | tee ~/htbuild-stock-sha.txt; ls -la /opt/rocm/lib/libhiptensor.so.0.1.70204")
out(o[-800:])
hb("tree still pristine?")
rc,o=run("cd ~/src/rocm-libraries && git status --porcelain | head -5; git rev-parse HEAD")
out(o[-500:])
hb("configure hipTensor out-of-tree: GPU_TARGETS='gfx1201;gfx1036' (NO gfx1010), prefix ~/hiptensor-gfx1201-1036-install")
rc,o=run(f"rm -rf ~/htbuild ~/hiptensor-gfx1201-1036-install; : > {LOG}; cmake -S ~/src/rocm-libraries/projects/hiptensor -B ~/htbuild -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=~/hiptensor-gfx1201-1036-install -DGPU_TARGETS='gfx1201;gfx1036' -DAMDGPU_TARGETS='gfx1201;gfx1036' -DCMAKE_CXX_COMPILER=/opt/rocm/bin/hipcc -DCMAKE_C_COMPILER=/opt/rocm/lib/llvm/bin/clang -DBUILD_TESTING=OFF -DHIPTENSOR_BUILD_TESTS=OFF -DHIPTENSOR_BUILD_SAMPLES=OFF -DCMAKE_EXPORT_COMPILE_COMMANDS=ON >> {LOG} 2>&1; echo CFG_RC=$?", timeout=1200)
out(o[-300:])
rc,o=run(f"grep -i -E 'composable|GPU_TARGETS|target' {LOG} | head -12; tail -3 {LOG}")
out(o[-2000:])
hb("TU count + arch sanity from compile_commands.json")
rc,o=run("python3 - <<'PY'\nimport json, re, collections\ncc=json.load(open('~/htbuild/compile_commands.json'))\nprint('total TUs:', len(cc))\narchs=collections.Counter()\nfor e in cc:\n    for m in re.findall(r'--offload-arch=(\\S+)', e['command']): archs[m]+=1\nprint('offload-arch counts:', dict(archs))\nprint('any gfx1010:', any('gfx1010' in e['command'] for e in cc))\nlibs=[e['file'] for e in cc if '/library/src/' in e['file']]\nprint('library/src TUs:', len(libs))\nPY")
out(o[-1200:])
out("[done] htbuild-configure")
