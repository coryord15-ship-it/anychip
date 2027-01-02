import subprocess, os, glob, time

# Reopen SCENE-PROMPT.txt on Cory's desktop and LEAVE IT UP.
# Cory's rule (Dec 14, 10:09 PM): no job closes his desktop windows.
# This job contains NO pkill and kills nothing.

cands = glob.glob("~/Desktop/SCENE-PROMPT.txt") + glob.glob("~/Desktop/*PROMPT*.txt")
print("PROMPT_CANDIDATES", cands)
target = cands[0] if cands else None
assert target, "SCENE-PROMPT.txt not found on Desktop"

env = dict(os.environ)
env.setdefault("DISPLAY", ":0")
env.setdefault("XDG_RUNTIME_DIR", "/run/user/1000")
env.setdefault("DBUS_SESSION_BUS_ADDRESS", "unix:path=/run/user/1000/bus")
# Wayland session: gnome-text-editor is a Wayland app; give it the session's wayland display if present
wl = glob.glob("/run/user/1000/wayland-*")
wl = [w for w in wl if not w.endswith(".lock")]
if wl:
    env.setdefault("WAYLAND_DISPLAY", os.path.basename(wl[0]))
print("ENV_DISPLAY", env.get("DISPLAY"), "WAYLAND_DISPLAY", env.get("WAYLAND_DISPLAY"))

p = subprocess.Popen(["gnome-text-editor", target],
                     stdout=open("~/scene-prompt-open.log", "ab"),
                     stderr=subprocess.STDOUT,
                     start_new_session=True, env=env)
print("LAUNCHED gnome-text-editor pid", p.pid, "file", target)
time.sleep(3)
r = subprocess.run(["pgrep", "-af", "gnome-text-editor"], capture_output=True, text=True)
print("PGREP:", r.stdout)
print("[done] reopen-prompt (editor left open, nothing killed)")
