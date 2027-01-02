#!/usr/bin/env python3
"""Assemble the batch B job body (fmtquant + vkhost + gguf + batchB main)."""
import base64
import os

HERE = os.path.dirname(os.path.abspath(__file__))


def read(name):
    with open(os.path.join(HERE, name), "r", encoding="utf-8") as fh:
        return fh.read()


def read_bytes(name):
    with open(os.path.join(HERE, name), "rb") as fh:
        return fh.read()


def build():
    probe_b64 = base64.b64encode(read_bytes("probe.spv")).decode()
    gemv_b64 = base64.b64encode(read_bytes("gemv.spv")).decode()
    parts = [
        "# AnyChip Vulkan batch B - assembled job body\n",
        read("fmtquant.py"),
        "\n",
        read("vkhost.py"),
        "\n",
        read("gguf.py"),
        "\n",
        f'PROBE_SPV_B64 = "{probe_b64}"\nGEMV_SPV_B64 = "{gemv_b64}"\n',
        read("batchB_main.py"),
    ]
    return "".join(parts)


if __name__ == "__main__":
    code = build()
    out = os.path.join(HERE, "assembled_jobB.py")
    with open(out, "w", encoding="utf-8") as fh:
        fh.write(code)
    print(f"wrote {out} ({len(code)} chars)")
