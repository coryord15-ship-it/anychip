print(open("~/joe-link/restart-waiter.log").read()[-2500:])
import subprocess
print(subprocess.run(["systemctl","--user","show","joe-link.service","-p","ActiveEnterTimestamp","--value"],capture_output=True,text=True).stdout)
print("[done] stalefix-readwaiter")
