import subprocess, os, json, time, datetime
def run(c,t=60):
    try:
        r=subprocess.run(c,shell=True,capture_output=True,text=True,timeout=t); return (r.stdout+r.stderr).strip(), r.returncode
    except Exception as e: return "ERR "+str(e), -1
def hb(m): print(f"[hb] {m}", flush=True)
GEN="~/scene-pilot/robin-hood-generator"
RUN="~/scene-pilot/run-pilot2"
os.makedirs(RUN, exist_ok=True)
ENVX="export DISPLAY=:0; unset WAYLAND_DISPLAY; export GDK_BACKEND=x11 MOZ_ENABLE_WAYLAND=0 XDG_RUNTIME_DIR=/run/user/1000 DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/1000/bus"
# ---------- wake the display + disable blanking for the session ----------
out,_=run(f"{ENVX}; xset -dpms 2>&1; xset s off 2>&1; xset dpms force on 2>&1; which xdotool && xdotool mousemove 100 100 mousemove 200 200 key Escape; gsettings set org.gnome.desktop.session idle-delay 0 2>&1; gsettings set org.gnome.desktop.screensaver lock-enabled false 2>&1; echo WAKE_DONE; pkill -f gnome-text-editor; sleep 1; nohup gnome-text-editor ~/Desktop/SCENE-PROMPT.txt >/dev/null 2>&1 & sleep 6; echo EDITOR_LAUNCHED",60)
print(out, flush=True)
def frame_stats(path,ss=2):
    code=f"import subprocess, statistics\nr=subprocess.run(['ffmpeg','-v','error','-ss','{ss}','-i','{path}','-vframes','1','-f','rawvideo','-pix_fmt','gray','-'],capture_output=True)\nd=r.stdout\nprint('bytes',len(d),'mean',round(sum(d)/max(len(d),1),2),'stdev',round(statistics.pstdev(d),2) if len(d)>1000 else 0)"
    o,_=run(f"python3 -c \"{code}\"",60); return o
# route A: x11grab after wake
run(f"{ENVX}; ffmpeg -y -hide_banner -loglevel error -f x11grab -video_size 1920x1080 -i :0 -t 4 {RUN}/test-x11.mp4",60)
print("X11_STATS", frame_stats(RUN+"/test-x11.mp4"), flush=True)
# route B: GNOME Shell screencast (compositor-level)
run(f"{ENVX}; gdbus call --session --dest org.gnome.Shell.Screencast --object-path /org/gnome/Shell/Screencast --method org.gnome.Shell.Screencast.Screencast '{RUN}/test-gnome.webm' '{{}}' ; sleep 5; gdbus call --session --dest org.gnome.Shell.Screencast --object-path /org/gnome/Shell/Screencast --method org.gnome.Shell.Screencast.StopScreencast; sleep 2; ls -l {RUN}/test-gnome.webm",90)
print("GNOME_STATS", frame_stats(RUN+"/test-gnome.webm"), flush=True)
print("[done] scene-captureprobe")
