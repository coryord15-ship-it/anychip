import json, os, subprocess

def out(kind, **kw):
    print("RESULT " + json.dumps({"kind": kind, **kw}), flush=True)

VCVARS = r"C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"
SRC = r"D:\tools\bisect30039\src"
out("vcvars_exists", v=os.path.isfile(VCVARS))
out("sdk_bin", items=sorted(os.listdir(r"D:\tools\vsdk-extract"))[:20] if os.path.isdir(r"D:\tools\vsdk-extract") else "missing")
out("sdk_include", v=os.path.isdir(r"D:\tools\vsdk-extract\Include\vulkan"))
out("sdk_lib", v=os.path.isfile(r"D:\tools\vsdk-extract\Lib\vulkan-1.lib"))

# git alone, no cmd chain
try:
    r = subprocess.run(["git", "-C", SRC, "rev-parse", "HEAD"], capture_output=True, text=True, timeout=60)
    out("git_direct", rc=r.returncode, text=(r.stdout + r.stderr).strip()[:200])
except Exception as e:
    out("git_direct", err=str(e))

# bat-file route: write a bat, run it, capture output directly
bat = r"D:\tools\bisect30039\probe.bat"
with open(bat, "w") as f:
    f.write("@echo off\r\n")
    f.write(f'call "{VCVARS}"\r\n')
    f.write("echo VCVARS_RC=%ERRORLEVEL%\r\n")
    f.write('set "PATH=D:\\tools\\vsdk-extract\\Bin;%PATH%"\r\n')
    f.write("where cl\r\n")
    f.write("where glslc\r\n")
    f.write("cl 2>&1 | findstr /C:\"Microsoft\"\r\n")
try:
    r = subprocess.run(["cmd", "/c", bat], capture_output=True, text=True, timeout=300)
    out("bat_probe", rc=r.returncode, text=(r.stdout + r.stderr).strip()[-800:])
except Exception as e:
    out("bat_probe", err=str(e))
print("PROGRESS label=debug done=1 total=1 value=done", flush=True)
