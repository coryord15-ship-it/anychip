import json, os, subprocess

BASE = r"D:\tools\bisect30039"
MODEL = r"D:\models\work\bisect30039\Qwen3.5-9B-Q4_K_M.gguf"
ENV = dict(os.environ)
ENV["GGML_VK_VISIBLE_DEVICES"] = "2"  # RX 5700 XT by enumeration; name-asserted below

def out(kind, **kw):
    print("RESULT " + json.dumps({"kind": kind, **kw}), flush=True)

def bench(tag, args, timeout):
    exe = os.path.join(BASE, "rel-" + tag, "llama-bench.exe")
    try:
        r = subprocess.run([exe] + args, capture_output=True, text=True, timeout=timeout, env=ENV)
        return r.returncode, (r.stdout or ""), (r.stderr or "")
    except subprocess.TimeoutExpired as e:
        so = e.stdout.decode() if isinstance(e.stdout, bytes) else (e.stdout or "")
        se = e.stderr.decode() if isinstance(e.stderr, bytes) else (e.stderr or "")
        return "TIMEOUT", so, se
    except Exception as e:
        return -1, "", f"ERR {e}"

for tag in ["b10455", "b11429"]:
    # Device identity check first (fast)
    rc, so, se = bench(tag, ["--list-devices"], 120)
    dev_lines = [l for l in (so + "\n" + se).splitlines() if "ggml_vulkan:" in l or "Vulkan" in l]
    named_5700 = any("RX 5700 XT" in l for l in dev_lines)
    named_9070 = any("RX 9070 XT" in l for l in dev_lines)
    out("devices", tag=tag, rc=str(rc), rx5700_listed=named_5700, rx9070_listed=named_9070,
        lines=dev_lines[:8])
    if not named_5700:
        out("abort", tag=tag, reason="5700 XT not the selected device; not benching")
        continue
    # Long-context prefill: the discriminating test (Kissshot config)
    rc, so, se = bench(tag, ["-m", MODEL, "-p", "4096,16384", "-n", "0", "-fa", "on",
                             "-ctk", "q4_0", "-ctv", "q4_0", "-ngl", "99", "-r", "1", "-o", "json"],
                       timeout=1500)
    out("bench_pp", tag=tag, rc=str(rc), stdout_tail=so.strip()[-1500:], stderr_tail=se.strip()[-500:])
    # TG sanity (regression signature: TG unchanged)
    rc, so, se = bench(tag, ["-m", MODEL, "-p", "512", "-n", "128", "-fa", "on",
                             "-ctk", "q4_0", "-ctv", "q4_0", "-ngl", "99", "-r", "1", "-o", "json"],
                       timeout=600)
    out("bench_tg", tag=tag, rc=str(rc), stdout_tail=so.strip()[-1200:], stderr_tail=se.strip()[-300:])
    print(f"PROGRESS label=endpoints done={1 if tag=='b10455' else 2} total=2 value={tag}", flush=True)

# VRAM baseline check via the b13721 build's device list (unfiltered)
try:
    r = subprocess.run([r"D:\tools\llamacpp-vulkan-current\llama-bench.exe", "--list-devices"],
                       capture_output=True, text=True, timeout=120)
    lines = [l for l in (r.stdout + r.stderr).splitlines() if "RX 5700 XT" in l and "MiB" in l]
    out("vram_after", lines=lines[:3])
except Exception as e:
    out("vram_after", err=str(e))
print("PROGRESS label=endpoints done=2 total=2 value=done", flush=True)
