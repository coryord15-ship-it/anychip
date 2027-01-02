"""Stack Saturday side-angle edit -- PC-side build (Q-tip's PC).

Waits for the source video in the shared inbox (D:\\Dropbox\\Dropbox\\joe-link\\inbox\\stack-source.mp4,
exact size), plus captions.srt in this job folder. Finds an ffmpeg on the PC
(job folder first, then ComfyUI's embedded imageio-ffmpeg, then D:\\videogen,
then PATH). Produces:
  stack-saturday-edit-pc.mp4       (1080x1920, graded, captioned, leveled)
  stack-saturday-edit-pc-lite.mp4  (720x1280, small)
Edit: trim two dead pauses + tail (jump cuts on book swaps), warm-cast fix,
contrast/saturation lift, light sharpen, captions burned in low-center,
audio high-pass + denoise + two-pass loudnorm to -14 LUFS / -1 dBTP.
Global wall-clock budget 6900 s (agent hard cap is 7200 s): every step
timeout is clamped to the time left, and the no-captions retry only runs
if the budget still has room. The ffmpeg binary ships inside this job
folder (105 MB) and the script waits for it to sync down before looking
for it -- an earlier run failed in 12 s because find_ffmpeg ran before
the binary had landed on the PC. Never raises out of main(); every failure
ends with a FATAL log line.
"""
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
STATUS = os.path.join(HERE, "stackedit-status.txt")
NAME = "stack-edit"
T0 = time.time()
BUDGET_S = 6900

SOURCE_SIZE = 96730178
SRT_SIZE = 2552
FFMPEG_SIZE = 105423872
INBOX_SOURCE = r"D:\Dropbox\Dropbox\joe-link\inbox\stack-source.mp4"
LOCAL_SOURCE = os.path.join(HERE, "source.mp4")
SRT = os.path.join(HERE, "captions.srt")
FFMPEG_LOCAL = os.path.join(HERE, "ffmpeg.exe")

# (start, end) source segments kept, in order
SEGMENTS = [(0.0, 29.9), (30.4, 56.6), (56.9, 61.0)]
TOTAL_DUR = sum(e - s for s, e in SEGMENTS)


def log(msg):
    line = "[%7.1f s] %s" % (time.time() - T0, msg)
    print(line, flush=True)
    try:
        with open(STATUS, "a", encoding="ascii", errors="replace") as f:
            f.write(line + "\n")
    except Exception:
        pass


def die(msg):
    log("FATAL: " + msg)
    log("=== %s FAILED ===" % NAME)
    sys.exit(1)


def budget_left():
    return BUDGET_S - (time.time() - T0)


def clamp_timeout(nominal):
    left = budget_left()
    if left < 60:
        die("global time budget exhausted (%.0f s left)" % left)
    return max(30, min(nominal, int(left)))


def wait_for_file(path, size, timeout_s, label):
    timeout_s = clamp_timeout(timeout_s)
    log("staging: waiting up to %d s for %s at exact size %d ..." % (timeout_s, label, size))
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            if os.path.isfile(path) and os.path.getsize(path) == size:
                log("staging: %s present at exact size" % label)
                return True
        except Exception:
            pass
        time.sleep(10)
    log("staging: %s NOT at expected size after %d s" % (label, timeout_s))
    return False


def find_ffmpeg():
    cand = os.path.join(HERE, "ffmpeg.exe")
    if os.path.isfile(cand):
        return cand
    pats = [
        r"D:\videogen\**\imageio_ffmpeg\binaries\ffmpeg*.exe",
        r"D:\videogen\**\ffmpeg*.exe",
        r"C:\ffmpeg\**\ffmpeg.exe",
    ]
    for pat in pats:
        hits = sorted(glob.glob(pat, recursive=True))
        if hits:
            return hits[0]
    w = shutil.which("ffmpeg")
    if w:
        return w
    return None


def run(cmd, timeout_s, label, full=False):
    """Run a command; return (combined stdout+stderr, error-or-None).

    Default returns only the last 3000 chars; full=True returns everything
    (the -filters listing is ~39 KB and the subtitles entry sits mid-list,
    so the probe must search the whole thing).
    """
    timeout_s = clamp_timeout(timeout_s)
    log("%s: %s" % (label, " ".join(os.path.basename(c) if i == 0 else c for i, c in enumerate(cmd))[:400]))
    try:
        p = subprocess.run(cmd, capture_output=True, text=True,
                           errors="replace", timeout=timeout_s)
    except subprocess.TimeoutExpired:
        return None, "%s timed out after %d s" % (label, timeout_s)
    except Exception as e:
        return None, "%s could not start: %s" % (label, e)
    combined = (p.stdout or "") + (p.stderr or "")
    tail = combined if full else combined[-3000:]
    if p.returncode != 0:
        return None, "%s exit %d: %s" % (label, p.returncode, combined[-1200:])
    return tail, None


def run_job():
    log("=== STACK EDIT %s: PC-side build ===" % NAME)
    try:
        with open(STATUS, "w", encoding="ascii") as f:
            f.write("")
    except Exception:
        pass
    os.chdir(HERE)

    if not wait_for_file(INBOX_SOURCE, SOURCE_SIZE, 900, "inbox source.mp4"):
        die("source video never synced to the inbox at the expected size")
    try:
        shutil.copyfile(INBOX_SOURCE, LOCAL_SOURCE)
        if os.path.getsize(LOCAL_SOURCE) != SOURCE_SIZE:
            die("source copy size mismatch")
    except SystemExit:
        raise
    except Exception as e:
        die("source copy failed: %s" % e)
    log("source copied into job folder")

    if not wait_for_file(SRT, SRT_SIZE, 600, "captions.srt"):
        die("captions.srt never arrived in the job folder at the expected size")

    # The ffmpeg binary is shipped inside this job folder (105 MB): the
    # script must WAIT for it to sync down before looking, or find_ffmpeg
    # runs before the file lands and reports "no ffmpeg" on a healthy PC.
    if not os.path.isfile(FFMPEG_LOCAL) or os.path.getsize(FFMPEG_LOCAL) != FFMPEG_SIZE:
        if not wait_for_file(FFMPEG_LOCAL, FFMPEG_SIZE, 900, "ffmpeg.exe"):
            die("ffmpeg.exe never synced to the job folder at the expected size")

    ff = find_ffmpeg()
    if not ff:
        die("no ffmpeg found on this PC (job folder, ComfyUI embedded, D:\\videogen, PATH)")
    log("ffmpeg: %s" % ff)

    tail, err = run([ff, "-hide_banner", "-filters"], 60, "probe filters", full=True)
    if err:
        die(err)
    has_subs = bool(re.search(r"\bsubtitles\b", tail or ""))
    log("subtitles filter available: %s" % has_subs)

    # --- step 1: the cut -------------------------------------------------
    fc = []
    for i, (s, e) in enumerate(SEGMENTS):
        fc.append("[0:v]trim=%.2f:%.2f,setpts=PTS-STARTPTS[v%d]" % (s, e, i))
        fc.append("[0:a]atrim=%.2f:%.2f,asetpts=PTS-STARTPTS[a%d]" % (s, e, i))
    ins = "".join("[v%d][a%d]" % (i, i) for i in range(len(SEGMENTS)))
    fc.append("%sconcat=n=%d:v=1:a=1[v][a]" % (ins, len(SEGMENTS)))
    cut = os.path.join(HERE, "cut.mp4")
    _, err = run([ff, "-y", "-v", "error", "-i", LOCAL_SOURCE,
                  "-filter_complex", ";".join(fc),
                  "-map", "[v]", "-map", "[a]",
                  "-c:v", "libx264", "-preset", "medium", "-crf", "16",
                  "-c:a", "aac", "-ar", "48000", cut],
                 900, "cut")
    if err:
        die(err)
    log("cut done: %.1f s of picture" % TOTAL_DUR)

    # --- step 2: loudnorm measure ---------------------------------------
    tail, err = run([ff, "-i", cut, "-vn", "-af",
                      "loudnorm=I=-14:TP=-1:LRA=11:print_format=json",
                      "-f", "null", "-"], 300, "loudnorm measure")
    if err:
        die(err)
    m = re.search(r"\{\s*\"input_i\".*?\}", tail or "", re.S)
    if not m:
        die("loudnorm measure: no JSON in ffmpeg output")
    try:
        meas = json.loads(m.group(0))
        ln = ("loudnorm=I=-14:TP=-1:LRA=11:measured_I=%s:measured_TP=%s:"
              "measured_LRA=%s:measured_thresh=%s:offset=%s:linear=false" % (
                  meas["input_i"], meas["input_tp"], meas["input_lra"],
                  meas["input_thresh"], meas["target_offset"]))
    except Exception as e:
        die("loudnorm measure: unusable JSON (%s)" % e)
    log("loudnorm measured: I=%s TP=%s LRA=%s thresh=%s offset=%s" % (
        meas["input_i"], meas["input_tp"], meas["input_lra"],
        meas["input_thresh"], meas["target_offset"]))
    audio_chain = "highpass=f=70,afftdn=nr=6:nf=-25," + ln

    # --- step 3: grade + captions + leveled audio ------------------------
    grade = ("eq=brightness=0.02:contrast=1.07:saturation=1.10,"
             "colorbalance=rs=-0.02:bs=0.03:rm=-0.01:bm=0.02,"
             "unsharp=5:5:0.5:5:5:0.0")
    style = ("FontName=Arial,FontSize=8,Bold=1,PrimaryColour=&HFFFFFF&,"
             "OutlineColour=&HAA000000&,Outline=1.2,Shadow=0,Alignment=2,MarginV=40")
    vf = grade
    captioned = False
    if has_subs:
        vf = grade + ",subtitles=captions.srt:force_style='" + style + "'"
        captioned = True
    out_full = os.path.join(HERE, "stack-saturday-edit-pc.mp4")

    def encode_full(vfilter, label, timeout_s):
        return run([ff, "-y", "-v", "error", "-i", cut,
                    "-vf", vfilter, "-af", audio_chain,
                    "-c:v", "libx264", "-preset", "medium", "-crf", "18",
                    "-c:a", "aac", "-b:a", "192k", "-ar", "48000",
                    "-movflags", "+faststart", out_full],
                   timeout_s, label)

    _, err = encode_full(vf, "final full", 2400)
    if err and captioned and budget_left() > 1600:
        log("final full failed WITH captions (%s); retrying without captions" % err[:200])
        _, err = encode_full(grade, "final full (no captions)", 1500)
        captioned = False
    if err:
        die(err)
    log("full edit done (captions burned in: %s)" % captioned)

    # --- step 4: lite copy ------------------------------------------------
    out_lite = os.path.join(HERE, "stack-saturday-edit-pc-lite.mp4")
    _, err = run([ff, "-y", "-v", "error", "-i", out_full,
                  "-vf", "scale=720:1280:flags=lanczos",
                  "-c:v", "libx264", "-preset", "medium", "-crf", "25",
                  "-maxrate", "3M", "-bufsize", "6M",
                  "-c:a", "aac", "-b:a", "160k",
                  "-movflags", "+faststart", out_lite],
                 900, "lite")
    if err:
        die(err)

    for p in (out_full, out_lite):
        log("output: %s (%.1f MB)" % (os.path.basename(p), os.path.getsize(p) / 1e6))
    log("=== STACK EDIT DONE in %.1f s (captions: %s) ===" % (time.time() - T0, captioned))


def main():
    try:
        run_job()
    except SystemExit:
        raise
    except Exception as e:
        die("unexpected: %s: %s" % (type(e).__name__, e))


if __name__ == "__main__":
    main()
