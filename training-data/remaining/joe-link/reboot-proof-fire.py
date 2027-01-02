import subprocess

subprocess.run(["shutdown", "/r", "/t", "10", "/c", "Joe Link reboot-proof test"], check=False)
print("reboot issued")
