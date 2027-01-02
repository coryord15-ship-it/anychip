#!/usr/bin/env python3
"""Lane2 job02: hipFFT on gfx1010 (step idx1) + gfx1201 (step idx2).
Deep inventory of librocfft/libhipfft code objects (full, no head truncation),
multi-arch caller: 1D C2C N=1024 + R2C N=1024, graded vs numpy FFT."""
import json, os, subprocess, time
os.nice(10); os.environ.setdefault("OMP_NUM_THREADS","8")
D="~/hunt-libs"; os.makedirs(D,exist_ok=True)
PH="~/joe-link/hunt-libs-phases.json"
def out(s=""): print(s,flush=True)
def hb(m=""): out(f"[hb] {time.strftime('%H:%M:%S')} {m}")
def flip(i,state,note):
    try:
        d=json.load(open(PH)); d["items"][i]["state"]=state; d["items"][i]["note"]=note
        d["updated"]=time.strftime("%Y-%m-%dT%H:%M:%S"); json.dump(d,open(PH,"w"),indent=1)
    except Exception as e: out(f"FLIP FAIL {e}")
def run(cmd,timeout=600,env=None):
    e=dict(os.environ)
    if env: e.update(env)
    try:
        r=subprocess.run(cmd,shell=True,capture_output=True,text=True,timeout=timeout,env=e)
        return r.returncode,(r.stdout or "")+(r.stderr or "")
    except subprocess.TimeoutExpired:
        return -9,"TIMEOUT"
# power recheck
for fn in ["0000:07:00.0","0000:07:00.1"]:
    p=f"/sys/bus/pci/devices/{fn}/power/control"
    rc,o=run(f"cat {p}"); v=o.strip(); out(f"POWER {fn} control={v}")
    if v!="on":
        run(f"echo on | sudo tee {p}"); rc,o=run(f"cat {p}"); out(f"POWER {fn} after={o.strip()}")
flip(1,"running","Job hunt-libs-02: hipFFT deep inventory + C2C/R2C caller build.")
# deep inventory
for so in ["librocfft.so.0.1.70204","libhipfft.so.0.1.70204"]:
    p=f"/opt/rocm/lib/{so}"
    rc,o=run(f"/opt/rocm/llvm/bin/llvm-objdump --offloading '{p}' 2>&1 | grep -oE 'gfx[0-9a-z]+' | sort | uniq -c",timeout=600)
    out(f"OBJDUMP-OFFLOADING {so} rc={rc}:\n{o[:1500]}")
    rc,o=run(f"/opt/rocm/bin/roc-obj-ls '{p}' 2>/dev/null | grep -oE 'gfx[0-9a-z]+' | sort | uniq -c",timeout=600)
    out(f"ROC-OBJ-LS {so} rc={rc}:\n{o[:1500]}")
rc,o=run("ls /opt/rocm/lib/rocfft/ 2>/dev/null | head -30; ls /opt/rocm/lib/rocfft/ 2>/dev/null | wc -l")
out("LIB/ROCFFT DIR:\n"+o[:1500])
SRC=r'''
#include <hip/hip_runtime.h>
#include <hipfft/hipfft.h>
#include <cstdio>
#include <cstring>
#include <string>
#define CK(x) do{auto e=(x); if(e!=hipSuccess){printf("HIPERR %s\n",hipGetErrorString(e)); return 5;}}while(0)
int main(int argc,char**argv){
 int dev=atoi(argv[1]); const char* want=argv[2]; const char* dir=argv[3];
 CK(hipSetDevice(dev)); hipDeviceProp_t p; CK(hipGetDeviceProperties(&p,dev));
 printf("DEVICE %s arch=%s\n",p.name,p.gcnArchName);
 if(std::string(p.name).find(want)==std::string::npos){printf("ABORT name mismatch want=%s\n",want);return 3;}
 const int N=1024;
 // deterministic input
 float* hin=new float[N*2]; unsigned s=1234567u; auto rnd=[&](){s^=s<<13;s^=s>>17;s^=s<<5;return (float)(s%2000)/1000.0f-1.0f;};
 for(int i=0;i<N*2;i++) hin[i]=rnd();
 char path[512];
 snprintf(path,512,"%s/in_c2c.bin",dir); FILE* f=fopen(path,"wb"); fwrite(hin,4,N*2,f); fclose(f);
 hipfftComplex *din,*dout; CK(hipMalloc(&din,N*sizeof(hipfftComplex))); CK(hipMalloc(&dout,N*sizeof(hipfftComplex)));
 CK(hipMemcpy(din,hin,N*sizeof(hipfftComplex),hipMemcpyHostToDevice));
 hipfftHandle plan; auto st=hipfftPlan1d(&plan,N,HIPFFT_C2C,1);
 printf("PLAN C2C st=%d\n",(int)st); if(st!=HIPFFT_SUCCESS) return 6;
 st=hipfftExecC2C(plan,din,dout,HIPFFT_FORWARD); CK(hipDeviceSynchronize());
 printf("EXEC C2C st=%d\n",(int)st); if(st!=HIPFFT_SUCCESS) return 7;
 float* hout=new float[N*2]; CK(hipMemcpy(hout,dout,N*sizeof(hipfftComplex),hipMemcpyDeviceToHost));
 snprintf(path,512,"%s/out_c2c.bin",dir); f=fopen(path,"wb"); fwrite(hout,4,N*2,f); fclose(f);
 hipfftDestroy(plan);
 // R2C
 float* rin=new float[N]; for(int i=0;i<N;i++) rin[i]=rnd();
 snprintf(path,512,"%s/in_r2c.bin",dir); f=fopen(path,"wb"); fwrite(rin,4,N,f); fclose(f);
 float* dr; hipfftComplex* dc; CK(hipMalloc(&dr,N*4)); CK(hipMalloc(&dc,(N/2+1)*sizeof(hipfftComplex)));
 CK(hipMemcpy(dr,rin,N*4,hipMemcpyHostToDevice));
 st=hipfftPlan1d(&plan,N,HIPFFT_R2C,1); printf("PLAN R2C st=%d\n",(int)st); if(st!=HIPFFT_SUCCESS) return 8;
 st=hipfftExecR2C(plan,dr,dc); CK(hipDeviceSynchronize()); printf("EXEC R2C st=%d\n",(int)st); if(st!=HIPFFT_SUCCESS) return 9;
 float* rout=new float[(N/2+1)*2]; CK(hipMemcpy(rout,dc,(N/2+1)*sizeof(hipfftComplex),hipMemcpyDeviceToHost));
 snprintf(path,512,"%s/out_r2c.bin",dir); f=fopen(path,"wb"); fwrite(rout,4,(N/2+1)*2,f); fclose(f);
 printf("CALLER DONE\n"); return 0;
}
'''
open(f"{D}/fft.cpp","w").write(SRC)
hb("building hipfft caller multi-arch")
rc,o=run(f"cd {D} && hipcc -O2 --offload-arch=gfx1010 --offload-arch=gfx1201 -o fft fft.cpp -L/opt/rocm/lib -lhipfft -lrocfft 2>&1 | tail -5")
out(o[-800:]); out(f"build rc={rc} exists={os.path.exists(D+'/fft')}")
import numpy as np
def grade(dev,tag):
    try:
        xin=np.fromfile(f"{D}/run{dev}/in_c2c.bin",dtype=np.float32).view(np.complex64)
        xout=np.fromfile(f"{D}/run{dev}/out_c2c.bin",dtype=np.float32).view(np.complex64)
        ref=np.fft.fft(xin)
        err=float(np.max(np.abs(xout-ref))); scale=float(np.max(np.abs(ref)))
        rin=np.fromfile(f"{D}/run{dev}/in_r2c.bin",dtype=np.float32)
        rout=np.fromfile(f"{D}/run{dev}/out_r2c.bin",dtype=np.float32).view(np.complex64)
        rref=np.fft.rfft(rin)
        rerr=float(np.max(np.abs(rout-rref))); rscale=float(np.max(np.abs(rref)))
        out(f"GRADE {tag} C2C maxerr={err:.3e} (scale {scale:.2f}, rel {err/scale:.2e}) R2C maxerr={rerr:.3e} (rel {rerr/rscale:.2e})")
        return err/scale<1e-4 and rerr/rscale<1e-4, err/scale, rerr/rscale
    except Exception as e:
        out(f"GRADE {tag} EXC {e}"); return False,None,None
results={}
for dev,want,idx,arch in [(1,"5700",1,"gfx1010"),(0,"9070",2,"gfx1201")]:
    if dev==0: flip(1,"done",results.get(1,"see job02 output")); flip(2,"running","Job hunt-libs-02: hipFFT caller on gfx1201.")
    os.makedirs(f"{D}/run{dev}",exist_ok=True)
    env={"TENSILE_AUTO_GSU_ALGO":"1"} if dev==0 else None
    rc,o=run(f"cd {D} && timeout 240 ./fft {dev} '{want}' {D}/run{dev}",timeout=300,env=env)
    out(f"FFT dev{dev} ({arch}) rc={rc}\n{o}")
    if rc==-9:
        results[idx]=f"HANG (subprocess timeout) on {arch}"
        flip(idx,"failed",f"hipFFT {arch}: HANG - caller subprocess timed out (240s).")
        continue
    if rc!=0 or "CALLER DONE" not in o:
        results[idx]=f"RUNS-BUT-FAILS rc={rc} on {arch}: {o.strip().splitlines()[-1][:150] if o.strip() else ''}"
        flip(idx,"failed",f"hipFFT {arch}: caller failed rc={rc} - see job output/record.")
        continue
    ok,rel,rrel=grade(dev,arch)
    results[idx]=(f"PRESENT+RUNS+CORRECT {arch}: C2C rel err {rel:.2e}, R2C rel err {rrel:.2e} vs numpy" if ok else f"PRESENT+RUNS+WRONG {arch}: C2C rel {rel}, R2C rel {rrel}")
    flip(idx,"done" if ok else "failed",f"hipFFT {arch}: {'CORRECT vs numpy FFT' if ok else 'WRONG vs numpy'} - C2C rel err {rel:.2e}, R2C rel err {rrel:.2e} (N=1024). Inventory: librocfft code objects per job output.")
out(f"FFT-RESULTS {results}")
out("JOB02 DONE")
