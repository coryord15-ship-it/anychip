import subprocess, os
GEN = "~/pullback-gemini-paste"
print("JOB_CWD", os.getcwd(), flush=True)
print("GEN_LISTING", subprocess.run(["ls", GEN], capture_output=True, text=True).stdout.strip().replace("\n", " "), flush=True)
p = subprocess.Popen(["python3", "-c", "import os; print('CHILD_CWD', os.getcwd())"], cwd=GEN,
                     stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
print(p.communicate()[0].strip(), flush=True)
p2 = subprocess.Popen(["pwd"], cwd=GEN, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
print("PWD_CHILD", p2.communicate()[0].strip(), flush=True)
print("[done] gemini-cwd-probe")
