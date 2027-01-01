"""Generate Dockerfiles from the C6 manifest.

Pinned lane uses the measured ROCm 7.2.4 image. Latest lane uses the
tracked latest ROCm snapshot. Host GPU driver stays on the machine.
Huge source builds are marked deferred in the image manifest.
"""
from __future__ import annotations

from pathlib import Path

from dependencies.load import load_manifest, repo_root

PINNED_BASE = "rocm/dev-ubuntu-24.04:7.2.4-complete"
LATEST_BASE = "rocm/dev-ubuntu-24.04:7.14.0-full"


def _deferred_ids(manifest, lane):
    ids = []
    for entry in manifest.get("entries") or []:
        plan = (entry.get("container") or {}).get(lane) or "in-image"
        if plan != "in-image" or entry.get("host_provided"):
            ids.append(entry["id"])
    return ids


def render_dockerfile(lane, *, root=None):
    manifest = load_manifest(root)
    if lane not in ("pinned", "latest"):
        raise ValueError("lane must be pinned or latest")
    base = PINNED_BASE if lane == "pinned" else LATEST_BASE
    rocm = "7.2.4" if lane == "pinned" else (
        next(e["latest_version"] for e in manifest["entries"] if e["id"] == "rocm")
    )
    glslang = "15.1.0" if lane == "pinned" else (
        next(e["latest_version"] for e in manifest["entries"] if e["id"] == "glslang")
    )
    torch = "2.11.0" if lane == "pinned" else (
        str(next(e["latest_version"] for e in manifest["entries"] if e["id"] == "pytorch-rocm")).lstrip("v")
    )
    torch_index = "https://download.pytorch.org/whl/rocm7.2" if lane == "pinned" else None
    deferred = ",".join(_deferred_ids(manifest, lane))
    if lane == "pinned":
        check_run = "RUN anychip deps check --lane pinned --container --strict"
        torch_install = (
            "RUN python3 -m pip install --break-system-packages "
            f"'torch=={torch}' --index-url {torch_index}"
        )
    else:
        check_run = (
            "RUN anychip deps check --lane latest --container "
            "|| echo latest-lane check did not fully match"
        )
        torch_install = (
            "RUN python3 -m pip install --break-system-packages "
            f"'torch=={torch}' "
            "|| python3 -c \"open('/opt/anychip/TORCH_DEFERRED','w')"
            ".write('torch install deferred\\\\n')\""
        )
    return f"""# Generated from dependencies/manifest.json. Do not edit by hand.
# Lane: {lane}. Host needs the GPU driver plus this image.
FROM {base}

ARG ANYCHIP_LANE={lane}
ARG ANYCHIP_ROCM={rocm}
ARG ANYCHIP_SNAPSHOT=dev

LABEL org.opencontainers.image.title="anychip-{lane}"
LABEL org.opencontainers.image.source="https://github.com/coryord15-ship-it/anychip"
LABEL anychip.lane="{lane}"
LABEL anychip.rocm="{rocm}"
LABEL anychip.deferred="{deferred}"

ENV ANYCHIP_CONTAINER=1
ENV ANYCHIP_LANE={lane}
ENV DEBIAN_FRONTEND=noninteractive
ENV PATH="/opt/rocm/bin:/opt/rocm/llvm/bin:${{PATH}}"

RUN apt-get update && apt-get install -y --no-install-recommends \\
        python3 python3-pip python3-venv git cmake ninja-build g++ \\
        ca-certificates \\
    && rm -rf /var/lib/apt/lists/*

WORKDIR /opt/anychip
COPY . /opt/anychip
RUN python3 -m pip install --break-system-packages -e .

# glslang: pinned lane needs the measured 15.1.0 toolchain.
RUN git clone --depth 1 --branch {glslang} https://github.com/KhronosGroup/glslang.git /tmp/glslang \\
    && cd /tmp/glslang \\
    && python3 update_glslang_sources.py \\
    && cmake -S /tmp/glslang -B /tmp/glslang/build -G Ninja -DCMAKE_BUILD_TYPE=Release -DENABLE_OPT=OFF \\
    && cmake --build /tmp/glslang/build \\
    && cmake --install /tmp/glslang/build \\
    && rm -rf /tmp/glslang

# Torch lane. Pinned installs the cited ROCm wheel. Do not fall back to
# the default CUDA wheel; that is a different pin.
{torch_install}

RUN python3 - <<'PY'
import json, os
from pathlib import Path
from dependencies.load import load_manifest
manifest = load_manifest("/opt/anychip")
lane = os.environ.get("ANYCHIP_LANE", "{lane}")
rows = []
for entry in manifest["entries"]:
    rows.append({{
        "id": entry["id"],
        "pinned": entry.get("version"),
        "latest": entry.get("latest_version"),
        "lane": lane,
        "host_provided": bool(entry.get("host_provided")),
        "container": (entry.get("container") or {{}}).get(lane),
    }})
Path("/opt/anychip/image-manifest.json").write_text(
    json.dumps({{
        "lane": lane,
        "rocm": os.environ.get("ANYCHIP_ROCM"),
        "snapshot": os.environ.get("ANYCHIP_SNAPSHOT", "dev"),
        "deferred": "{deferred}".split(",") if "{deferred}" else [],
        "torch_deferred": Path("/opt/anychip/TORCH_DEFERRED").is_file(),
        "components": rows,
    }}, indent=2) + "\\n"
)
PY

# Pinned-lane in-container check must pass for in-image pinned entries.
# Latest-lane check is informational.
{check_run}

CMD ["anychip", "deps", "check", "--lane", "{lane}", "--container", "--json"]
"""


def write_dockerfiles(*, root=None):
    root = Path(root) if root else repo_root()
    out = root / "containers"
    out.mkdir(parents=True, exist_ok=True)
    written = []
    for lane in ("pinned", "latest"):
        path = out / f"Dockerfile.{lane}"
        path.write_text(render_dockerfile(lane, root=root), encoding="utf-8")
        written.append(str(path.relative_to(root)))
    return written
