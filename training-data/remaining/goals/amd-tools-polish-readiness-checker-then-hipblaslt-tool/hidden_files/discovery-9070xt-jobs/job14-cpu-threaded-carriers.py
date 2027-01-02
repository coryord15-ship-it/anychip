#!/usr/bin/env python3
"""Job 14: flagged CPU carrier refinement, staged only.

The Dec 12 final grid record noted the CPU row used system numpy
(effectively single-threaded, ~0.054 TF sgemm), while the combo's CPU
side in venv-torch62 was properly threaded (~0.55 TF, uncapped record).
This job remeasures only the fp32/fp64 carriers on the original real
2048^3 operands, alternating interpreters in one session. Threads are
capped at eight and the job is niced, so results are not presented as a
full-machine replacement row and no profile cell is overwritten.
"""
import json, os, subprocess, sys, time

OUT = "~/discovery-9070xt"
WORKER = OUT + "/cpu_threaded_worker.py"
RESULT = OUT + "/cells_job14_cpu_threaded_carriers_staged.json"

def hb(msg):
    print(f"[hb {time.strftime('%H:%M:%S')}] {msg}", flush=True)

worker_src = r'''
import json, os, sys, time
import numpy as np
OUT="~/discovery-9070xt"; dtype=sys.argv[1]
try: os.sched_setaffinity(0, set(range(8)))
except Exception: pass
A=np.load(OUT+"/A2048.npy"); B=np.load(OUT+"/B2048.npy"); Cref=np.load(OUT+"/Cref2048.npy")
dt=np.float32 if dtype=="fp32" else np.float64
X=np.ascontiguousarray(A,dtype=dt); Y=np.ascontiguousarray(B,dtype=dt)
X@Y
times=[]
C=None
for _ in range(3):
 t0=time.perf_counter(); C=X@Y; times.append(time.perf_counter()-t0)
med=sorted(times)[1]; M=N=K=2048
err=float(np.sqrt(np.sum((C.astype(np.float64)-Cref)**2))/np.sqrt(np.sum(Cref**2)))
try:
 np.show_config()
except Exception: pass
print("RESULT_JSON "+json.dumps({"dtype":dtype,"python":sys.executable,"numpy":np.__version__,"times_s":times,"median_s":med,"tf":2.0*M*N*K/med/1e12,"error":err,"threads_env":{k:os.environ.get(k) for k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS")}}))
'''

def main():
    os.nice(10)
    for name in ("A2048.npy", "B2048.npy", "Cref2048.npy"):
        p=os.path.join(OUT,name); hb(f"operand {name}: {os.path.getsize(p)} bytes")
    open(WORKER,"w").write(worker_src)
    env=dict(os.environ, OPENBLAS_NUM_THREADS="8", OMP_NUM_THREADS="8", MKL_NUM_THREADS="8", NUMEXPR_NUM_THREADS="8")
    interpreters=[("venv-torch62","~/venv-torch62/bin/python"),("system","/usr/bin/python3")]
    runs=[]
    # Alternating order in one session; second round reverses order.
    plan=[]
    for dtype in ("fp32","fp64"):
        plan += [(dtype,interpreters[0]),(dtype,interpreters[1]),(dtype,interpreters[1]),(dtype,interpreters[0])]
    for i,(dtype,(label,exe)) in enumerate(plan,1):
        hb(f"run {i}/{len(plan)} {dtype} {label}")
        cp=subprocess.run([exe,WORKER,dtype],env=env,text=True,capture_output=True,timeout=600)
        print(cp.stdout[-3000:],flush=True)
        if cp.returncode: raise RuntimeError(f"{label} {dtype} rc={cp.returncode}: {cp.stderr[-2000:]}")
        line=[x for x in cp.stdout.splitlines() if x.startswith("RESULT_JSON ")][-1]
        r=json.loads(line[12:]); r["stack"]=label; r["order"]=i; runs.append(r)
    summary={}
    for dtype in ("fp32","fp64"):
        summary[dtype]={}
        for label,_ in interpreters:
            vals=[r["tf"] for r in runs if r["dtype"]==dtype and r["stack"]==label]
            summary[dtype][label]={"tf_runs":vals,"tf_median":sorted(vals)[len(vals)//2] if len(vals)%2 else sum(sorted(vals))/2,"errors":[r["error"] for r in runs if r["dtype"]==dtype and r["stack"]==label]}
        a=summary[dtype]["venv-torch62"]["tf_median"]; b=summary[dtype]["system"]["tf_median"]
        summary[dtype]["venv_over_system_same_session"]=a/b
    doc={"status":"STAGED refinement; canonical profiles unchanged","protocol":"original real Qwen4 2048^3 operands, CPU FP64 Cref, alternating interpreters, 8-thread cap, nice 10, warmup + 3 reps per subprocess","runs":runs,"summary":summary}
    json.dump(doc,open(RESULT,"w"),indent=2)
    hb("SUMMARY "+json.dumps(summary,sort_keys=True)); hb("wrote "+RESULT)

if __name__=="__main__": main()
