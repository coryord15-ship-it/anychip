"""CLI for Phase 10 export, verify, import, and key generation.

Usage:
  anychip keygen --out /tmp/anychip-key.json
  anychip export --sign --key /tmp/anychip-key.json --device gfx1201 --out /tmp/bundle.json
  anychip verify /tmp/bundle.json
  anychip import /tmp/bundle.json
  anychip --private export --sign --key KEY --from-records records.json --out bundle.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from trust.bundle import (
    build_bundle,
    import_bundle,
    load_imported,
    load_records_file,
    records_from_profile,
    validate_bundle,
)
from trust.private import activate_private, is_private, redact_record
from trust.sign import generate_keypair, load_keypair, sign_bundle, verify_bundle, write_keypair
from unit_variation.common import repo_root, sku_id_for_device, write_json


def _default_key_path():
    env = os.environ.get("ANYCHIP_KEY")
    if env:
        return Path(env)
    return Path.home() / ".config" / "anychip" / "signing-key.json"


def cmd_keygen(args):
    path = Path(args.out) if args.out else _default_key_path()
    keypair = generate_keypair()
    write_keypair(path, keypair)
    public = {
        "alg": keypair["alg"],
        "public_key": keypair["public_key"],
        "public_key_id": keypair["public_key_id"],
        "path": str(path),
    }
    if args.json:
        print(json.dumps(public, indent=2, sort_keys=True))
    else:
        print(f"wrote signing key to {path}")
        print(f"public_key_id: {keypair['public_key_id']}")
        print("Keep the private key off shared disks. Nothing is uploaded.")
    return 0


def _load_key(args):
    path = Path(args.key) if getattr(args, "key", None) else _default_key_path()
    if not path.is_file():
        raise FileNotFoundError(
            f"signing key not found at {path}; run `anychip keygen --out {path}`")
    return load_keypair(path)


def cmd_export(args):
    if args.private or is_private():
        activate_private()
    root = repo_root()
    records = []
    samples = []
    fixture = False
    label = None
    if args.from_records:
        records, samples, blob = load_records_file(args.from_records)
        fixture = bool(blob.get("fixture")) if isinstance(blob, dict) else False
        label = blob.get("label") if isinstance(blob, dict) else None
        if not records and isinstance(blob, dict) and blob.get("cells"):
            records = blob.get("records") or []
    elif args.device:
        records = records_from_profile(root, args.device)
        sku = sku_id_for_device(args.device)
        sample_path = root / "samples" / "records" / f"{sku}.json"
        if sample_path.is_file():
            with open(sample_path, encoding="utf-8") as fh:
                sample_set = json.load(fh)
            samples = sample_set.get("samples") or []
    else:
        print("anychip export: pass --device or --from-records", file=sys.stderr)
        return 2
    if is_private() or args.private:
        records = redact_record(records, force=True)
        samples = redact_record(samples, force=True)
    bundle = build_bundle(
        records=records,
        samples=samples,
        root=root,
        device=args.device,
        private=bool(args.private or is_private()),
        fixture=fixture,
        label=label,
        bundle_id=args.bundle_id,
    )
    if args.sign:
        keypair = _load_key(args)
        bundle = sign_bundle(bundle, keypair)
        problems = validate_bundle(bundle, require_signature=True)
        if problems:
            print("export invalid: " + "; ".join(problems), file=sys.stderr)
            return 1
    out = Path(args.out) if args.out else None
    if out:
        write_json(out, bundle)
        if not args.json:
            print(f"wrote {out}")
            print(f"environment_hash: {bundle['environment_hash']}")
            print(f"result_hash: {bundle['result_hash']}")
            if bundle.get("signature"):
                print(f"signature: ed25519 {bundle['signature']['public_key_id']}")
    if args.json or not out:
        print(json.dumps(bundle, indent=2, sort_keys=True, default=str))
    return 0


def cmd_verify(args):
    path = Path(args.bundle)
    with open(path, encoding="utf-8") as fh:
        bundle = json.load(fh)
    problems = validate_bundle(bundle, require_signature=True)
    result = verify_bundle(bundle)
    ok = result.get("ok") and not problems
    payload = {
        "ok": ok,
        "problems": problems + (result.get("problems") or []),
        "environment_hash": result.get("environment_hash"),
        "result_hash": result.get("result_hash"),
        "public_key_id": result.get("public_key_id"),
        "alg": "ed25519",
        "bundle_id": bundle.get("bundle_id"),
    }
    if args.json:
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        if ok:
            print(f"verify ok: {bundle.get('bundle_id')}")
            print(f"environment_hash: {payload['environment_hash']}")
            print(f"result_hash: {payload['result_hash']}")
        else:
            print("verify FAILED", file=sys.stderr)
            for item in payload["problems"]:
                print(f"  {item}", file=sys.stderr)
    return 0 if ok else 1


def cmd_import(args):
    path = Path(args.bundle)
    with open(path, encoding="utf-8") as fh:
        bundle = json.load(fh)
    dest = args.out
    result = import_bundle(bundle, dest=dest, require_valid_signature=True)
    if args.json:
        print(json.dumps({
            "path": result["path"],
            "bundle_id": bundle.get("bundle_id"),
            "verification": result.get("verification"),
            "sku_id": bundle.get("sku_id"),
        }, indent=2, sort_keys=True, default=str))
    else:
        print(f"imported {bundle.get('bundle_id')} -> {result['path']}")
        print("report card: anychip report <device>  (Trust section)")
    return 0


def cmd_imported(args):
    rows = load_imported(args.sku, dest=args.path)
    print(json.dumps(rows, indent=2, sort_keys=True, default=str))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(prog="anychip-trust",
                                 description="Phase 10 signed results")
    ap.add_argument("--private", action="store_true")
    sub = ap.add_subparsers(dest="command")

    kg = sub.add_parser("keygen", help="generate an Ed25519 signing key")
    kg.add_argument("--out", default=None)
    kg.add_argument("--json", action="store_true")

    ex = sub.add_parser("export", help="export a submission bundle")
    ex.add_argument("--sign", action="store_true")
    ex.add_argument("--key", default=None)
    ex.add_argument("--device", default=None)
    ex.add_argument("--from-records", default=None)
    ex.add_argument("--out", default=None)
    ex.add_argument("--bundle-id", default=None)
    ex.add_argument("--json", action="store_true")
    ex.add_argument("--private", action="store_true")

    vf = sub.add_parser("verify", help="verify a signed bundle")
    vf.add_argument("bundle")
    vf.add_argument("--json", action="store_true")

    im = sub.add_parser("import", help="import a signed bundle into the local report card")
    im.add_argument("bundle")
    im.add_argument("--out", default=None)
    im.add_argument("--json", action="store_true")

    ls = sub.add_parser("imported", help="list imported bundles")
    ls.add_argument("--sku", default=None)
    ls.add_argument("--path", default=None)

    args = ap.parse_args(argv)
    if args.private:
        activate_private()
    try:
        if args.command == "keygen":
            return cmd_keygen(args)
        if args.command == "export":
            return cmd_export(args)
        if args.command == "verify":
            return cmd_verify(args)
        if args.command == "import":
            return cmd_import(args)
        if args.command == "imported":
            return cmd_imported(args)
    except (ValueError, FileNotFoundError, OSError) as exc:
        print(f"anychip {args.command}: {exc}", file=sys.stderr)
        return 1
    ap.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
