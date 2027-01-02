import subprocess
def run(cmd, timeout=600):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return (r.stdout + r.stderr)
TL = "~/src/rocm-libraries-1010lt/projects/hipblaslt/tensilelite/tensilelite"
print(run(f"sed -n '34,50p' {TL}/Components/MAC_F16_HPA.py"), flush=True)
print(run("python3 -c \"import yaml,os; d=yaml.safe_load(open(os.path.expanduser('~/stage3-fp16/attempt4/gfx1010_Cijk_Alik_Bljk_HSS_BH_Bias_HAS_SAV_UserArgs.yaml'))); print('UseDotInstruction:', [s.get('UseDotInstruction') for s in d[5]])\""), flush=True)
print(run(f"grep -rn 'v_dot2_f32_f16' {TL}/TensileInstructions/ {TL}/Common/ 2>/dev/null | head -n 8; grep -rn 'dot2' ~/hipblaslt-1010-build/tensilelite/rocisa/rocisa/*.py 2>/dev/null | head -n 5"), flush=True)
print(run("grep -rn '1010' ~/src/rocm-libraries-1010lt/projects/hipblaslt/tensilelite/rocisa/rocisa/isa.py 2>/dev/null | head -n 5; find ~/src/rocm-libraries-1010lt/projects/hipblaslt/tensilelite -name '*.py' -path '*rocisa*' | head"), flush=True)
print("DONE_STAGE3_JOBH9", flush=True)
