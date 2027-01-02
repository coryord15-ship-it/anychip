import subprocess, os, time
for pat in ['[l]lama-server','[g]gml-rpc-server','[l]lama-bench','[l]lama-cli']:
    subprocess.run(['pkill','-f',pat], capture_output=True)
LOG=os.path.expanduser('~/stage2-seed/build_resume1.log')
print("HB build resume start", flush=True)
with open(LOG,'w') as lf:
    p = subprocess.Popen(['make','-j12'], cwd=os.path.expanduser('~/hipblaslt-1010-build'),
                         stdout=lf, stderr=subprocess.STDOUT)
    t0=time.time()
    while p.poll() is None:
        time.sleep(50)
        tail = subprocess.run(['tail','-n','1',LOG], capture_output=True, text=True).stdout.strip()
        print(f"HB build {int(time.time()-t0)}s last: {tail[:200]}", flush=True)
        if time.time()-t0 > 6400:
            p.terminate(); print("HB build TIMEOUT-TERMINATE at 6400s", flush=True); break
    rc = p.poll()
print("MAKE_RC", rc, flush=True)
tail = subprocess.run(['tail','-n','40',LOG], capture_output=True, text=True).stdout
print(tail[-5000:], flush=True)
if rc == 0:
    print("HB install start", flush=True)
    with open(os.path.expanduser('~/stage2-seed/build_install1.log'),'w') as lf:
        p2 = subprocess.Popen(['make','install'], cwd=os.path.expanduser('~/hipblaslt-1010-build'),
                              stdout=lf, stderr=subprocess.STDOUT)
        t0=time.time()
        while p2.poll() is None:
            time.sleep(50)
            print(f"HB install {int(time.time()-t0)}s", flush=True)
            if time.time()-t0 > 1200:
                p2.terminate(); print("HB install TIMEOUT", flush=True); break
        rc2 = p2.poll()
    print("INSTALL_RC", rc2, flush=True)
    lst = subprocess.run("ls ~/hipblaslt-gfx1010-install/ 2>/dev/null; ls ~/hipblaslt-gfx1010-install/lib/ 2>/dev/null | head -n 20; find ~/hipblaslt-gfx1010-install -name '*gfx1010*' 2>/dev/null | head -n 20; du -sh ~/hipblaslt-gfx1010-install 2>/dev/null", shell=True, capture_output=True, text=True)
    print(lst.stdout + lst.stderr, flush=True)
print("DONE_STAGE2_JOBY", flush=True)
