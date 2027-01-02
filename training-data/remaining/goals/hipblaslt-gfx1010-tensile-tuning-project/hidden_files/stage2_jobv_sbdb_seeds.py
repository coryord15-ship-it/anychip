import subprocess, os
for pat in ['[l]lama-server','[g]gml-rpc-server','[l]lama-bench','[l]lama-cli']:
    subprocess.run(['pkill','-f',pat], capture_output=True)
def run(cmd, timeout=900):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return (r.stdout + r.stderr)
BASE='~/src/rocm-libraries-1010lt/projects/hipblaslt/tensilelite/tensilelite/Tests/unit/characterization/_codegen/data/gfx1100'
out=[]
for name in ['SB','DB']:
    src=f'{BASE}/{name}.yaml'
    txt=open(src).read()
    lines=txt.splitlines(keepends=True)
    print(name, 'head raw:', [l.rstrip() for l in lines[:4]], flush=True)
    print(name, 'ISA grep:', run(f"grep -n 'ISA:' {src} | head -n 6"), flush=True)
    lines[1]='- gfx1010'+chr(10); lines[2]='- gfx1010'+chr(10); lines[3]='- [Device 731f]'+chr(10)
    t=''.join(lines)
    n=t.count('ISA: [11, 0, 0]')
    print(name, 'ISA count', n, flush=True)
    if n==0:
        print(name, 'ISA raw context:', run(f"grep -n -A3 'ISA' {src} | head -n 20"), flush=True)
        continue
    t=t.replace('ISA: [11, 0, 0]','ISA: [10, 1, 0]')
    d=f'~/hipblaslt-seed-{name.lower()}'
    os.makedirs(d, exist_ok=True)
    p=f'{d}/gfx1010_{name}_seed.yaml'
    open(p,'w').write(t)
    print(name, 'wrote', p, os.path.getsize(p), flush=True)
print("DONE_STAGE2_JOBV", flush=True)
