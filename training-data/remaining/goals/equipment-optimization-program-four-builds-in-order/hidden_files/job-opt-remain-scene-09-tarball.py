import subprocess, os, time
def run(c,t=600):
    print("RUN",c[:140],flush=True)
    try:
        r=subprocess.run(c,shell=True,capture_output=True,text=True,timeout=t)
        print((r.stdout+r.stderr)[-2500:]); print("RC",r.returncode,flush=True); return r
    except Exception as e:
        print("ERR",e,flush=True); return None
HOME="~"; GEN=HOME+"/scene-pilot/robin-hood-generator"
if not os.path.exists(HOME+"/blender-4.0.2-linux-x64/blender"):
    run(f"cd {HOME} && curl -L --fail -o blender-4.0.2-linux-x64.tar.xz https://download.blender.org/release/Blender4.0/blender-4.0.2-linux-x64.tar.xz && ls -l blender-4.0.2-linux-x64.tar.xz && tar -xf blender-4.0.2-linux-x64.tar.xz && ls blender-4.0.2-linux-x64/blender",t=1800)
run(HOME+"/blender-4.0.2-linux-x64/blender --version | head -3",t=120)
print("FLUID_PROBE_TARBALL_START",flush=True)
t0=time.time()
r=subprocess.run(f"{HOME}/blender-4.0.2-linux-x64/blender -b --python probe_fluid.py -- bake 2>&1 | tee ~/scene-pilot/fluid-probe-tarball.log; echo PROBE_PIPE_EXIT=${{PIPESTATUS[0]}}",shell=True,capture_output=True,text=True,timeout=1800,cwd=GEN)
print("FLUID_WALL_S",round(time.time()-t0,1))
print(r.stdout[-3000:])
print("[done] scene-tarball")
