# phase0-dump-analyze.py -- Joe Link v2 Phase 0: name the driver that
# faulted in the Nov 30, 2026 blue screen.
# Target dump (from Event 1001): C:\Windows\Minidump\113026-30625-01.dmp
# Steps: locate cdb.exe (WinDbg / Debugging Tools); if missing, install
# Microsoft.WinDbg via winget (approved by Cory Nov 30).
# If the dump is not readable from this session (Minidump is ACL'd),
# make ONE elevated attempt via a UAC prompt on the PC desktop and
# poll for its output file. Writes only inside its own temp work dir.
# Prints exactly one JSON object.

import glob
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time

DUMP = r"C:\Windows\Minidump\113026-30625-01.dmp"
WORK = os.path.join(tempfile.gettempdir(), "jl-phase0-dump")
SYMBOLS = os.path.join(WORK, "symbols")
SYMPATH = "srv*%s*https://msdl.microsoft.com/download/symbols" % SYMBOLS
CDB_CMDS = "!analyze -v; .bugcheck; lm; q"

report = {"job": "phase0-dump-analyze", "dump_path": DUMP}
try:
    os.makedirs(SYMBOLS, exist_ok=True)
except Exception as e:
    report["workdir_error"] = "%s" % e


def run(cmd, timeout=120):
    r = subprocess.run(cmd, capture_output=True, text=True,
                       errors="replace", timeout=timeout)
    return (r.stdout or ""), (r.stderr or ""), r.returncode


# --- 1) Is the dump readable from this session? --------------------------
readable = False
try:
    with open(DUMP, "rb") as f:
        f.read(64)
    readable = True
    report["dump_size"] = os.path.getsize(DUMP)
except Exception as e:
    report["dump_read_error"] = "%s" % e
report["dump_readable"] = readable


# --- 2) Locate cdb.exe ----------------------------------------------------
def find_cdb():
    w = shutil.which("cdb")
    if w:
        return w, "path"
    for cand in (
            r"C:\Program Files (x86)\Windows Kits\10\Debuggers\x64\cdb.exe",
            r"C:\Program Files\Windows Kits\10\Debuggers\x64\cdb.exe",
            r"C:\Program Files (x86)\Windows Kits\8.1\Debuggers\x64\cdb.exe"):
        if os.path.exists(cand):
            return cand, "sdk"
    try:
        out, _, _ = run(["powershell", "-NoProfile", "-Command",
                         "(Get-AppxPackage Microsoft.WinDbg)"
                         ".InstallLocation"], timeout=60)
        loc = out.strip().splitlines()
        if loc and loc[0]:
            for sub in (r"amd64\cdb.exe", r"cdb.exe"):
                cand = os.path.join(loc[0], sub)
                if os.path.exists(cand):
                    return cand, "appx"
    except Exception:
        pass
    for pat in (r"C:\Program Files\WindowsApps\Microsoft.WinDbg_*"
                r"\amd64\cdb.exe",):
        hits = glob.glob(pat)
        if hits:
            return hits[0], "windowsapps"
    return None, None


cdb, cdb_source = find_cdb()
if cdb is None:
    wg = shutil.which("winget")
    report["winget_found"] = bool(wg)
    if wg:
        try:
            out, err, rc = run(
                [wg, "install", "--id", "Microsoft.WinDbg", "-e",
                 "--accept-package-agreements",
                 "--accept-source-agreements",
                 "--disable-interactivity"], timeout=900)
            report["winget_rc"] = rc
            report["winget_tail"] = (out + err).strip()[-600:]
        except Exception as e:
            report["winget_error"] = "%s" % e
        cdb, cdb_source = find_cdb()
report["cdb_path"] = cdb
report["cdb_source"] = cdb_source


# --- 3) Parse helper -------------------------------------------------------
def parse(text):
    got = {}
    pats = {
        "probably_caused_by": r"Probably caused by : (.+)",
        "module_name": r"MODULE_NAME: (.+)",
        "image_name": r"IMAGE_NAME: (.+)",
        "failure_bucket": r"FAILURE_BUCKET_ID: (.+)",
        "bugcheck_str": r"BUGCHECK_STR: (.+)",
        "process_name": r"PROCESS_NAME: (.+)",
    }
    for key, pat in pats.items():
        m = re.search(pat, text)
        if m:
            got[key] = m.group(1).strip()
    frames = []
    in_stack = False
    for line in text.splitlines():
        if "STACK_TEXT" in line:
            in_stack = True
            continue
        if in_stack:
            if line.strip() == "":
                if frames:
                    break
                continue
            frames.append(line.strip())
            if len(frames) >= 15:
                break
    if frames:
        got["stack_top"] = frames
    return got


# --- 4) Analyze ------------------------------------------------------------
analysis_text = None
if cdb and readable:
    try:
        out, err, rc = run([cdb, "-z", DUMP, "-y", SYMPATH,
                            "-c", CDB_CMDS], timeout=1200)
        analysis_text = out + "\n" + err
        report["elevation"] = "not_needed"
        report["cdb_rc"] = rc
    except Exception as e:
        report["cdb_error"] = "%s" % e
elif cdb and not readable:
    # One elevated attempt: helper script + UAC prompt on the desktop.
    helper = os.path.join(WORK, "analyze_elevated.ps1")
    outfile = os.path.join(WORK, "analysis.txt")
    donefile = os.path.join(WORK, "analysis.done")
    for stale in (outfile, donefile):
        try:
            os.remove(stale)
        except Exception:
            pass
    ps_body = (
        "$cdb = '" + cdb.replace("'", "''") + "'\n"
        "$dump = '" + DUMP + "'\n"
        "$sym = '" + SYMPATH.replace("'", "''") + "'\n"
        "$out = '" + outfile.replace("'", "''") + "'\n"
        "& $cdb -z $dump -y $sym -c '" + CDB_CMDS + "' "
        "| Out-File -FilePath $out -Encoding utf8\n"
        "New-Item -ItemType File -Path '" +
        donefile.replace("'", "''") + "' -Force | Out-Null\n"
    )
    try:
        with open(helper, "w") as f:
            f.write(ps_body)
        launch = (
            "Start-Process powershell -Verb RunAs -ArgumentList "
            "'-NoProfile','-ExecutionPolicy','Bypass','-File',"
            "'\"" + helper.replace("'", "''") + "\"'"
        )
        lout, lerr, lrc = run(
            ["powershell", "-NoProfile", "-Command", launch],
            timeout=60)
        if lrc != 0:
            report["elevation"] = "declined_or_failed"
            report["elevation_launch_error"] = \
                (lout + lerr).strip()[-400:]
        else:
            report["elevation"] = "prompt_launched"
            deadline = time.time() + 420
            while time.time() < deadline:
                if os.path.exists(donefile):
                    report["elevation"] = "granted"
                    try:
                        with open(outfile, "r",
                                  encoding="utf-8-sig",
                                  errors="replace") as f:
                            analysis_text = f.read()
                    except Exception as e:
                        report["analysis_read_error"] = "%s" % e
                    break
                time.sleep(5)
            if analysis_text is None and \
                    report["elevation"] == "prompt_launched":
                report["elevation"] = "waiting_or_declined"
    except Exception as e:
        report["elevation"] = "error: %s" % e
else:
    report["elevation"] = "n/a (no cdb)"

if analysis_text:
    report["analysis"] = parse(analysis_text)
    report["analysis_tail"] = analysis_text.strip()[-3000:]
else:
    report["analysis"] = None

print(json.dumps(report, indent=1, default=str))
