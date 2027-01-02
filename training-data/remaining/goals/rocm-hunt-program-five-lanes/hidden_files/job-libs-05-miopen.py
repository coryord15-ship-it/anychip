#!/usr/bin/env python3
"""Lane2 job05: MIOpen on gfx1010 (idx7) + gfx1201 (idx8).
Tiny forward conv: in 1x3x16x16, w 8x3x3x3, pad1 stride1 -> out 1x8x16x16.
Find via miopenFindConvolutionForwardAlgorithmEx (1 algo), then forward.
Graded vs naive numpy conv (system python3). Subprocess timeout 600s per arch
(MIOpen first-run find/RTC is slow by nature)."""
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
def run(cmd,timeout=900,env=None):
    e=dict(os.environ)
    if env: e.update(env)
    try:
        r=subprocess.run(cmd,shell=True,capture_output=True,text=True,timeout=timeout,env=e)
        return r.returncode,(r.stdout or "")+(r.stderr or "")
    except subprocess.TimeoutExpired:
        return -9,"TIMEOUT"
for fn in ["0000:07:00.0","0000:07:00.1"]:
    p=f"/sys/bus/pci/devices/{fn}/power/control"
    rc,o=run(f"cat {p}"); out(f"POWER {fn} control={o.strip()}")
    if o.strip()!="on": run(f"echo on | sudo tee {p}")
flip(7,"running","Job hunt-libs-05: MIOpen tiny forward conv (Find+Forward) on gfx1010; first-run find/RTC may take minutes.")
SRC=r'''
#include <hip/hip_runtime.h>
#include <miopen/miopen.h>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
#define CK(x) do{auto e=(x); if(e!=hipSuccess){printf("HIPERR %s\n",hipGetErrorString(e)); fflush(stdout); return 5;}}while(0)
#define MS(x) do{auto s=(x); printf("%s st=%d\n",#x,(int)s); fflush(stdout); if(s!=miopenStatusSuccess) return 6;}while(0)
static float frand(unsigned& s){ s^=s<<13; s^=s>>17; s^=s<<5; return (float)(s%2000)/1000.0f-1.0f; }
int main(int argc,char**argv){
 int dev=atoi(argv[1]); const char* want=argv[2]; const char* dir=argv[3];
 CK(hipSetDevice(dev)); hipDeviceProp_t p; CK(hipGetDeviceProperties(&p,dev));
 printf("DEVICE %s arch=%s\n",p.name,p.gcnArchName); fflush(stdout);
 if(std::string(p.name).find(want)==std::string::npos){printf("ABORT name mismatch want=%s\n",want);return 3;}
 const int Nn=1,C=3,H=16,W=16,K=8,R=3,S=3;
 std::vector<float> hin(Nn*C*H*W), hw(K*C*R*S);
 unsigned s=777u; for(auto&v:hin) v=frand(s); for(auto&v:hw) v=frand(s);
 char path[512];
 snprintf(path,512,"%s/in.bin",dir); FILE* f=fopen(path,"wb"); fwrite(hin.data(),4,hin.size(),f); fclose(f);
 snprintf(path,512,"%s/w.bin",dir); f=fopen(path,"wb"); fwrite(hw.data(),4,hw.size(),f); fclose(f);
 float *din,*dw,*dout; CK(hipMalloc(&din,hin.size()*4)); CK(hipMalloc(&dw,hw.size()*4));
 CK(hipMemcpy(din,hin.data(),hin.size()*4,hipMemcpyHostToDevice)); CK(hipMemcpy(dw,hw.data(),hw.size()*4,hipMemcpyHostToDevice));
 miopenHandle_t handle; MS(miopenCreate(&handle));
 miopenTensorDescriptor_t inDesc,wDesc,outDesc;
 MS(miopenCreateTensorDescriptor(&inDesc)); MS(miopenCreateTensorDescriptor(&wDesc)); MS(miopenCreateTensorDescriptor(&outDesc));
 MS(miopenSet4dTensorDescriptor(inDesc,miopenFloat,Nn,C,H,W));
 MS(miopenSet4dTensorDescriptor(wDesc,miopenFloat,K,C,R,S));
 miopenConvolutionDescriptor_t convDesc; MS(miopenCreateConvolutionDescriptor(&convDesc));
 MS(miopenInitConvolutionDescriptor(convDesc,miopenConvolution,miopenPaddingDefault,1,1,1,1,1,1,miopenFloat));
 int on,oc,oh,ow; MS(miopenGetConvolutionForwardOutputTensor(convDesc,inDesc,wDesc,&on,&oc,&oh,&ow));
 printf("OUTDIMS %d %d %d %d\n",on,oc,oh,ow); fflush(stdout);
 MS(miopenSet4dTensorDescriptor(outDesc,miopenFloat,on,oc,oh,ow));
 CK(hipMalloc(&dout,(size_t)on*oc*oh*ow*4));
 size_t wsSize=0; MS(miopenConvolutionForwardGetWorkSpaceSize(handle,inDesc,wDesc,convDesc,outDesc,&wsSize));
 printf("WSSIZE=%zu\n",wsSize); fflush(stdout);
 void* ws=nullptr; if(wsSize) CK(hipMalloc(&ws,wsSize));
 int found=0; miopenConvAlgoPerf_t perf;
 auto fst=miopenFindConvolutionForwardAlgorithmEx(handle,inDesc,din,wDesc,dw,convDesc,outDesc,dout,1,&found,&perf,ws,wsSize,false);
 printf("FIND st=%d found=%d algo=%d\n",(int)fst,found,(int)(found?perf.fwd_algo:0)); fflush(stdout);
 if(fst!=miopenStatusSuccess||!found) return 7;
 float alpha=1.0f,beta=0.0f;
 auto cst=miopenConvolutionForward(handle,&alpha,inDesc,din,wDesc,dw,convDesc,perf.fwd_algo,&beta,outDesc,dout,ws,wsSize);
 auto e=hipDeviceSynchronize(); printf("FWD st=%d sync=%s\n",(int)cst,hipGetErrorString(e)); fflush(stdout);
 if(cst!=miopenStatusSuccess) return 8;
 std::vector<float> hout((size_t)on*oc*oh*ow); CK(hipMemcpy(hout.data(),dout,hout.size()*4,hipMemcpyDeviceToHost));
 snprintf(path,512,"%s/out.bin",dir); f=fopen(path,"wb"); fwrite(hout.data(),4,hout.size(),f); fclose(f);
 printf("CALLER DONE\n"); fflush(stdout); return 0;
}
'''
open(f"{D}/miopen.cpp","w").write(SRC)
hb("building miopen caller multi-arch")
rc,o=run(f"cd {D} && hipcc -O2 --offload-arch=gfx1010 --offload-arch=gfx1201 -o miopen_c miopen.cpp -L/opt/rocm/lib -lMIOpen 2>&1 | tail -4")
out(o[-600:]); out(f"build rc={rc} exists={os.path.exists(D+'/miopen_c')}")
GRADE=r'''
import numpy as np, sys
d=sys.argv[1]
x=np.fromfile(d+"/in.bin",dtype=np.float32).reshape(1,3,16,16).astype(np.float64)
w=np.fromfile(d+"/w.bin",dtype=np.float32).reshape(8,3,3,3).astype(np.float64)
xp=np.pad(x,((0,0),(0,0),(1,1),(1,1)))
ref=np.zeros((1,8,16,16))
for k in range(8):
    for i in range(16):
        for j in range(16):
            ref[0,k,i,j]=np.sum(xp[0,:,i:i+3,j:j+3]*w[k])
out=np.fromfile(d+"/out.bin",dtype=np.float32).reshape(1,8,16,16)
err=float(np.max(np.abs(out-ref))); scale=float(np.max(np.abs(ref)))
print(f"GRADE CONV_REL={err/scale:.3e}")
'''
open(f"{D}/grade_miopen.py","w").write(GRADE)
results={}
for dev,want,idx,arch in [(1,"5700",7,"gfx1010"),(0,"9070",8,"gfx1201")]:
    if dev==0:
        flip(7,"done" if results.get(7,{}).get("ok") else "failed",results.get(7,{}).get("note","see job05"))
        flip(8,"running","Job hunt-libs-05: MIOpen tiny forward conv on gfx1201.")
    if not os.path.exists(f"{D}/miopen_c"):
        results[idx]={"ok":False,"note":f"MIOpen {arch}: caller BUILD FAILED - see job05."}; continue
    dd=f"{D}/mrun{dev}"; os.makedirs(dd,exist_ok=True)
    env={"TENSILE_AUTO_GSU_ALGO":"1"} if dev==0 else None
    hb(f"running miopen caller dev{dev} (timeout 600s)")
    rc,o=run(f"cd {D} && timeout 600 ./miopen_c {dev} '{want}' {dd}",timeout=700,env=env)
    out(f"MIOPEN dev{dev} ({arch}) rc={rc}\n{o[-2500:]}")
    if rc==-9:
        results[idx]={"ok":False,"note":f"MIOpen {arch}: HANG - caller subprocess timed out at 600s during find/forward."}; continue
    if rc!=0 or "CALLER DONE" not in o:
        last=o.strip().splitlines()[-1][:140] if o.strip() else ""
        results[idx]={"ok":False,"note":f"MIOpen {arch}: RUNS-BUT-FAILS rc={rc} ({last}) - verbatim in record."}; continue
    rc2,o2=run(f"python3 {D}/grade_miopen.py {dd}",timeout=300)
    out(f"GRADE {arch}: {o2.strip()[:300]}")
    rel=None
    for tok in o2.split():
        if tok.startswith("CONV_REL="): rel=float(tok.split("=")[1])
    ok = rel is not None and rel<1e-4
    results[idx]={"ok":ok,"note":f"MIOpen {arch}: {'PRESENT+RUNS+CORRECT' if ok else 'PRESENT+RUNS+WRONG'} - conv fwd 1x3x16x16 * 8x3x3x3 pad1 vs naive numpy (FP64) rel err {rel}."}
flip(8,"done" if results.get(8,{}).get("ok") else "failed",results.get(8,{}).get("note","see job05"))
out(f"MIOPEN-RESULTS {results}")
out("JOB05 DONE")
