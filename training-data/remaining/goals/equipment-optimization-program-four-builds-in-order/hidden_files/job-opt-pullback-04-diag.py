import subprocess, os
def run(c,t=120):
    try:
        r=subprocess.run(c,shell=True,capture_output=True,text=True,timeout=t); return (r.stdout+r.stderr).strip()
    except Exception as e: return "ERR "+str(e)
GEN="~/pullback-generator"; RUN="~/pullback-runs/pilot1"
print("CONSOLE_LOG", flush=True)
print(run(f"grep -E 'BUILD DONE|RENDER DONE|Error|Traceback|Segmentation' {GEN}/logs/render-pilot-stock.log | head -20; echo ---; head -30 {GEN}/logs/render-pilot-stock.log"), flush=True)
print("TIMING_FRAGMENT", run(f"cat {GEN}/renders/pilot/build_render_timing.json 2>/dev/null | head -c 900"), flush=True)
print("FRAME_STATS", flush=True)
open(RUN+"/framestats.py","w").write("""import subprocess, statistics
for n in (1, 48, 96):
    p='"""+GEN+"""/renders/pilot/frame_%04d.png' % n
    r=subprocess.run(['ffmpeg','-v','error','-i',p,'-vframes','1','-f','rawvideo','-pix_fmt','gray','-'],capture_output=True)
    d=r.stdout
    if d: print('frame',n,'bytes',len(d),'MEAN',round(sum(d)/len(d),2),'STDEV',round(statistics.pstdev(d),2))
    else: print('frame',n,'NO-DATA')
""")
print(run(f"python3 {RUN}/framestats.py",120), flush=True)
print("CRASH_HEAD", run("head -30 /tmp/blender.crash.txt 2>/dev/null || echo no-crash-file"), flush=True)
print("SCREENCAST_LOG", run(f"cat {RUN}/screencast.log 2>/dev/null; echo ---; tail -5 {RUN}/desktop-runner.out 2>/dev/null"), flush=True)
print("REC_LS", run(f"ls -la {RUN}/; ls {GEN}/renders/pilot | head -3; ls {GEN}/renders/pilot | wc -l"), flush=True)
print("[done] pullback-diag")
