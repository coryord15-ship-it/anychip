data=open("~/vulkan-compare/recon.txt").read()
i=data.find("=== hipmgr")
print(data[i:i+3500])
import time; print("HOLD",flush=True); time.sleep(10)
