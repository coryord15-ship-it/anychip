import subprocess, os, glob
def run(c, t=60):
    try:
        r = subprocess.run(c, shell=True, capture_output=True, text=True, timeout=t)
        return (r.stdout + r.stderr).strip()
    except Exception as e:
        return "ERR " + str(e)

RUN = "~/scene-pilot/run-pilot2"
GEN = "~/scene-pilot/robin-hood-generator"
SES = "export DISPLAY=:0 XDG_RUNTIME_DIR=/run/user/1000 DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/1000/bus; "

print("=== run-pilot2 dir listing (what exists tells us how far desktop_runner got) ===")
print(run(f"ls -la {RUN} {RUN}/../ 2>/dev/null | head -40"))
print("=== desktop-runner.out ===")
print(run(f"tail -30 {RUN}/desktop-runner.out 2>/dev/null"))
print("=== screencast-start.log ===")
print(run(f"cat {RUN}/screencast-start.log 2>/dev/null"))
print("=== screencast-stop.log ===")
print(run(f"cat {RUN}/screencast-stop.log 2>/dev/null"))
print("=== runner.log (the terminal's tee) ===")
print(run(f"tail -30 {RUN}/runner.log 2>/dev/null; echo RC=$?"))
print("=== processes on the desktop session ===")
print(run(SES + "pgrep -af 'blender|gnome-terminal|desktop_runner|pilot_runner|generate.sh|ffmpeg|record' | grep -v pgrep"))
print("=== is desktop_runner still alive? ===")
print(run("pgrep -af 'desktop_runner|pilot_runner' | grep -v pgrep; echo ---"))
print("=== gnome-terminal installed? ===")
print(run("which gnome-terminal gnome-text-editor; dpkg -l | grep -i gnome-terminal | head -2"))
print("=== frames landed? ===")
print(run(f"ls {GEN}/renders/pilot-run/pilot 2>/dev/null | wc -l; ls -la {GEN}/pilot.mp4 {GEN}/timing-pilot.json 2>/dev/null"))
print("=== generate.sh recent logs ===")
print(run(f"ls -lat {GEN}/logs 2>/dev/null | head; tail -15 {GEN}/logs/* 2>/dev/null | head -40"))
print("=== session type ===")
print(run("loginctl list-sessions --no-legend 2>/dev/null; loginctl show-session $(loginctl list-sessions --no-legend | awk 'NR==1{print $1}') -p Type -p Display -p State 2>/dev/null"))
print("[done] scene-diag1 (read-only)")
