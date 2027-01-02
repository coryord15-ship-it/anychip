import subprocess
def sh(cmd):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    return (r.stdout + r.stderr).strip()
print(sh("ls -d ~/*venv* ~/venv* 2>/dev/null; ls ~/stage9-proof 2>/dev/null | head"))
print(sh("for p in $(ls -d ~/*venv*/bin/python 2>/dev/null); do echo \"== $p\"; "
         "ROCR_VISIBLE_DEVICES=1 $p -c 'import torch; print(torch.__version__, \"gfx1010\" in str(torch.cuda.get_arch_list()))' 2>&1 | head -2; done"))
print(sh("ls ~/rocblas-gfx1010-install/lib 2>/dev/null | head -5; ls ~/hipblaslt-gfx1010-install/lib 2>/dev/null | head -5"))
