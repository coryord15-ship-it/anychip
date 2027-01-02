# ==== AnyChip card 14 discovery: find Windows llama.cpp Vulkan
# binaries on this PC (the repo lane profile points at a Linux build
# dir, so a Windows binary may not exist). Read-only.
import glob
import json
import os

TARGETS = ("llama-server.exe", "llama-bench.exe", "llama-cli.exe")
ROOTS = [r"~\.lmstudio", r"~",
         r"D:\models", r"D:\src", r"D:\llama.cpp", r"D:\tools",
         r"D:\sp-ai", r"D:\Dropbox\Dropbox\joe-link", r"C:\llama.cpp",
         r"C:\Program Files\LM Studio"]
found = []
steps = [0]


def progress(label):
    steps[0] += 1
    print(f"PROGRESS label=discovery done={steps[0]} total=6 "
          f"value={label}", flush=True)


def walk_find(root, max_depth=7):
    if not os.path.isdir(root):
        return
    root_depth = root.rstrip("\\").count("\\")
    for dirpath, dirnames, filenames in os.walk(root):
        depth = dirpath.count("\\") - root_depth
        if depth > max_depth:
            dirnames[:] = []
            continue
        for fn in filenames:
            if fn.lower() in TARGETS:
                p = os.path.join(dirpath, fn)
                try:
                    sz = os.path.getsize(p)
                except OSError:
                    sz = -1
                found.append({"path": p, "size": sz})
                print("FOUND " + p, flush=True)


def main():
    print("ANYCHIP CARD 14 - LLAMA BINARY DISCOVERY", flush=True)
    for root in ROOTS:
        walk_find(root)
        progress(os.path.basename(root.rstrip("\\")) or root)
    # PATH lookup too
    for name in TARGETS:
        for d in os.environ.get("PATH", "").split(";"):
            p = os.path.join(d, name)
            if os.path.isfile(p):
                found.append({"path": p, "size": os.path.getsize(p),
                              "via": "PATH"})
    model_dir = r"D:\models\llm\unsloth\Qwen4-35B-A3B-GGUF"
    models = []
    if os.path.isdir(model_dir):
        for fn in sorted(os.listdir(model_dir)):
            p = os.path.join(model_dir, fn)
            if os.path.isfile(p):
                models.append({"name": fn,
                               "size_gb": os.path.getsize(p) / 1e9})
    print("RESULT " + json.dumps(
        {"kind": "discovery", "binaries": found, "models": models},
        separators=(",", ":")), flush=True)
    try:
        agent_dir = os.path.dirname(os.path.dirname(os.getcwd()))
        rpath = os.path.join(agent_dir,
                             "anychip-results-discovery.json")
        with open(rpath, "w", encoding="utf-8") as fh:
            json.dump({"binaries": found, "models": models}, fh)
        print("RESULTS_FILE_WRITTEN " + rpath, flush=True)
    except Exception as exc:
        print(f"RESULTS_FILE_WRITE_FAILED: {type(exc).__name__}: {exc}",
              flush=True)
    print("=== ANYCHIP-RESIDENT-DISCOVERY DONE (status=done) ===",
          flush=True)


main()
