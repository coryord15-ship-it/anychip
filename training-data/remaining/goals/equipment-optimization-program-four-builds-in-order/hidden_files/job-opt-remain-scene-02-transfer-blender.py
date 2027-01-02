import base64, os, hashlib, subprocess, sys, time
DEST='~/scene-pilot/robin-hood-generator'
os.makedirs(DEST, exist_ok=True)
FILES=[
 ('generate.sh', 'TRAINING_PAYLOAD payloads/188f8bc6a741e1d0.b64.txt', '7473154ee2421ac90eaf650c1888e825', 4848),
 ('rh_build.py', 'TRAINING_PAYLOAD payloads/306bbddac7b7eaea.b64.txt', '7186c628bc4d80347366e15563a92943', 53507),
 ('assemble.py', 'TRAINING_PAYLOAD payloads/94f6ba0cb9a822db.b64.txt', 'a1b76c79088259d711dccc03b61ac6cf', 3510),
 ('sfx.py', 'TRAINING_PAYLOAD payloads/b1d5a94124ab34ff.b64.txt', 'fe4c2f16a003e15400a2a528952c7877', 7080),
 ('probe_fluid.py', 'TRAINING_PAYLOAD payloads/1b770793d0338477.b64.txt', '49025f09991cfb8c9e4768291e2c5000', 4998),
 ('README.md', 'TRAINING_PAYLOAD payloads/4fca9740771f2ab9.b64.txt', '4d2e4db6e8b83005b218a284ac96a011', 4873),
 ('GRADE-NOTE.md', 'TRAINING_PAYLOAD payloads/14832bab80c843ab.b64.txt', 'c6256643b7bc5b4ec77098b849269886', 3781),
]

ok=True
for name,b64,md5,size in FILES:
    data=base64.b64decode(b64)
    p=os.path.join(DEST,name)
    open(p,'wb').write(data)
    h=hashlib.md5(open(p,'rb').read()).hexdigest()
    good = (h==md5 and os.path.getsize(p)==size)
    ok = ok and good
    print("WROTE",p,os.path.getsize(p),"md5",h,"OK" if good else "MISMATCH")
os.chmod(os.path.join(DEST,'generate.sh'),0o755)
print("TRANSFER_OK",ok)
def run(c,t=1800):
    print("RUN",c[:120],flush=True)
    r=subprocess.run(c,shell=True,capture_output=True,text=True,timeout=t)
    print((r.stdout+r.stderr)[-3000:]); print("RC",r.returncode,flush=True); return r
# Blender apt install (proven route)
r=run("which blender || (sudo -n apt-get update -qq && sudo -n DEBIAN_FRONTEND=noninteractive apt-get install -y blender)",t=3000)
print(run("blender --version 2>&1 | head -5; dpkg -l blender | tail -1",t=60).stdout)
print("[done] scene-transfer-blender")
