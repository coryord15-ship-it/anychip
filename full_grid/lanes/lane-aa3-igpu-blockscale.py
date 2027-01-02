#!/usr/bin/env python3
"""Lane AA2/AA3: isolated per-cell block-scaled attempts on a non-9070 GPU. Usage: lane-aa23-isolated-blockscale.py <needle> <label>
Each cell in its OWN subprocess (segfault contained): (1) dtype lookup for the MX/NV format name, (2) fp8-carrier _scaled_mm attempt on the device. WONT text is the recorded result; these cells route to the emulation track (lanes T, AA4) per the ladder. Full-grid run."""
import subprocess, sys
CHILD=r"""
import torch, sys
needle, fmt, dtname, n = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
try:
    dt=getattr(torch, dtname) if dtname!="none" else getattr(torch, fmt.replace("-","_"))
    print("DTYPE-OK", dt)
except Exception as e:
    print("DTYPE-WONT", type(e).__name__, str(e)[:150])
target=None
for i in range(torch.cuda.device_count()):
    if needle in torch.cuda.get_device_name(i): target=i
dev=f"cuda:{target}"
a=torch.randn(n,n,device=dev)*0.1; b=torch.randn(n,n,device=dev)*0.1
sa=torch.tensor(1.0,device=dev); sb=torch.tensor(1.0,device=dev)
c=torch._scaled_mm(a.to(torch.float8_e4m3fn),b.to(torch.float8_e4m3fn).t(),scale_a=sa,scale_b=sb,out_dtype=torch.float32)
torch.cuda.synchronize(); print("SCALEDMM-OK")
"""
FMTS=[("mxfp8-e4m3","float8_e4m3fn"),("mxfp8-e5m2","float8_e5m2"),("mxfp6-e2m3","none"),("mxfp4-e2m1","none"),("mxint8","none"),("nvfp4-e2m1","none")]
def main():
    needle,label=sys.argv[1],sys.argv[2]; cells=0
    for fmt,dtname in FMTS:
        for n in (256,1024):
            try:
                p=subprocess.run([sys.executable,"-c",CHILD,needle,fmt,dtname,str(n)],capture_output=True,text=True,timeout=300)
            except subprocess.TimeoutExpired:
                print(f"WONT {label} blockscale {fmt} {n}^3: timeout 300s",flush=True); continue
            out=((p.stdout or "")+(p.stderr or "")).strip()
            if p.returncode==0 and "SCALEDMM-OK" in out:
                print(f"RUNS {label} blockscale {fmt} {n}^3: fp8-carrier scaled_mm ran",flush=True); cells+=1
            else:
                tail=[l for l in out.splitlines() if l.strip()]
                why=" | ".join(tail[-2:])[:300] if tail else f"rc={p.returncode} no output"
                print(f"WONT {label} blockscale {fmt} {n}^3: rc={p.returncode} {why}",flush=True)
    print(f"CELLS {cells}")
if __name__=="__main__": main()
