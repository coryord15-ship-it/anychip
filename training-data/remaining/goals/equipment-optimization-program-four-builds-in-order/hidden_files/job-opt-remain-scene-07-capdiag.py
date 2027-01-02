import subprocess
def run(c,t=90):
    try:
        r=subprocess.run(c,shell=True,capture_output=True,text=True,timeout=t); return (r.stdout+r.stderr).strip()
    except Exception as e: return "ERR "+str(e)
RUN="~/scene-pilot/run-pilot2"
ENVX="export DISPLAY=:0 XDG_RUNTIME_DIR=/run/user/1000 DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/1000/bus; unset WAYLAND_DISPLAY; export GDK_BACKEND=x11"
print("LS", run(f"ls -la {RUN}; pgrep -af 'gnome-text-editor|gnome-shell' | head -5"))
print("DRM", run("cat /sys/class/drm/card*/status 2>/dev/null; ls /dev/dri/"))
print("IDLE", run(f"{ENVX}; gsettings get org.gnome.desktop.session idle-delay; gdbus call --session --dest org.freedesktop.ScreenSaver --object-path /org/freedesktop/ScreenSaver --method org.freedesktop.ScreenSaver.SimulateUserActivity; echo SIM_RC_$?"))
print("SCREencast_TRY", run(f"{ENVX}; rm -f {RUN}/t2.webm; gdbus call --session --dest org.gnome.Shell.Screencast --object-path /org/gnome/Shell/Screencast --method org.gnome.Shell.Screencast.Screencast '{RUN}/t2.webm' '{{}}'; echo START_RC_$?; sleep 5; gdbus call --session --dest org.gnome.Shell.Screencast --object-path /org/gnome/Shell/Screencast --method org.gnome.Shell.Screencast.StopScreencast; echo STOP_RC_$?; sleep 2; ls -l {RUN}/t2.webm 2>&1"))
print("KMSGRAB_TRY", run(f"sudo -n ffmpeg -y -hide_banner -loglevel error -f kmsgrab -framerate 5 -i - -vf 'hwdownload,format=bgr0' -t 2 {RUN}/test-kms.mp4 2>&1 | head -5; ls -l {RUN}/test-kms.mp4 2>&1; python3 -c \"import subprocess,statistics; r=subprocess.run(['ffmpeg','-v','error','-ss','1','-i','{RUN}/test-kms.mp4','-vframes','1','-f','rawvideo','-pix_fmt','gray','-'],capture_output=True); d=r.stdout; print('KMS bytes',len(d),'mean',round(sum(d)/max(len(d),1),2),'stdev',round(statistics.pstdev(d),2) if len(d)>1000 else 0)\"",120))
print("[done] scene-capdiag")
