"""CI entry: python -m dependencies.validate"""
from __future__ import annotations

import json
import sys

from dependencies.load import load_json, manifest_path, validate_manifest


def main(argv=None):
    data = load_json(manifest_path())
    problems = validate_manifest(data)
    if problems:
        print("deps manifest invalid:")
        for item in problems:
            print(f"  - {item}")
        return 1
    print("deps manifest valid")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
