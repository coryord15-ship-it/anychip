import os
import shlex
import subprocess


def _box_path(env_name, default):
    return os.path.expanduser(os.environ.get(env_name, default))


PROBE_FP16 = _box_path("ANYCHIP_PROBE_FP16", "~/stage9-proof/probe_fp16.cpp")
HIPBLASLT_INSTALL = _box_path(
    "ANYCHIP_HIPBLASLT_GFX1010_INSTALL", "~/hipblaslt-gfx1010-install")
LIB_PROOF12 = _box_path("ANYCHIP_LIB_PROOF12", "~/stage12-work/lib-proof12")
STAGE3_PROBE = _box_path("ANYCHIP_STAGE3_PROBE", "~/stage3/probe/probe.cpp")
Q_PROBE = shlex.quote(PROBE_FP16)
Q_INSTALL = shlex.quote(HIPBLASLT_INSTALL)
Q_PROOF = shlex.quote(LIB_PROOF12)
Q_STAGE3 = shlex.quote(STAGE3_PROBE)


def run(cmd, timeout=120):
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return (r.stdout + r.stderr)
    except Exception as e:
        return f"<error: {e}>"

print("heartbeat runner-recon start", flush=True)
parts = []
parts.append("=== fp16 probe: output format lines ===\n" + run(
    f"grep -nE 'printf|cout' {Q_PROBE} | head -30"))
parts.append("=== fp16 probe: fails accounting ===\n" + run(
    f"grep -nE 'PROBE_FAILS|fails|FAIL' {Q_PROBE} | head -20"))
probe_dir = shlex.quote(os.path.dirname(PROBE_FP16) or ".")
probe_base = os.path.basename(PROBE_FP16)
parts.append("=== fp16 probe: corrected term present ===\n" + run(
    f"grep -n 'bias\\[i\\]' {Q_PROBE}; ls -la {probe_dir}/{probe_base}*"))
parts.append("=== stage3 fp32 probe: output format lines ===\n" + run(
    f"grep -nE 'printf|cout' {Q_STAGE3} | head -30"))
parts.append("=== lib-proof12 gfx1010 files ===\n" + run(
    f"ls {Q_PROOF}/library/gfx1010/"))
parts.append("=== production install gfx1010 files ===\n" + run(
    f"ls {Q_INSTALL}/lib/hipblaslt/library/gfx1010/ | head -20; du -sh {Q_INSTALL}"))
parts.append("=== free disk ===\n" + run("df -h ~ | tail -1"))
text = "\n".join(parts)
print("heartbeat runner-recon done", flush=True)
print(text[-7500:])
