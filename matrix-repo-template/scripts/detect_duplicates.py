#!/usr/bin/env python3
"""Detect duplicate submissions by result_hash or bundle_id."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def load_bundles(paths):
    bundles = []
    for raw in paths:
        path = Path(raw)
        if path.suffix.lower() != ".json":
            continue
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
        data["_path"] = str(path)
        bundles.append(data)
    return bundles


def find_duplicates(bundles):
    by_result = {}
    by_id = {}
    dups = []
    for bundle in bundles:
        rid = bundle.get("result_hash")
        bid = bundle.get("bundle_id")
        path = bundle.get("_path")
        if rid:
            if rid in by_result:
                dups.append({
                    "kind": "result_hash",
                    "value": rid,
                    "paths": [by_result[rid], path],
                })
            else:
                by_result[rid] = path
        if bid:
            if bid in by_id:
                dups.append({
                    "kind": "bundle_id",
                    "value": bid,
                    "paths": [by_id[bid], path],
                })
            else:
                by_id[bid] = path
    return dups


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+")
    args = ap.parse_args(argv)
    dups = find_duplicates(load_bundles(args.paths))
    if dups:
        print("DUPLICATE submissions:")
        for item in dups:
            print(f"  {item['kind']} {item['value']}: {item['paths']}")
        return 1
    print("no duplicates")
    return 0


if __name__ == "__main__":
    sys.exit(main())
