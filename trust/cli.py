"""CLI for Phase 10 export, verify, import, and keygen.

Usage:
  anychip export --sign --out bundle.json
  anychip verify bundle.json
  anychip import bundle.json --out imported/last-import.json
  anychip keygen --out ~/.anychip/ed25519.json
  python3 -m trust export --sign --private --out /tmp/bundle.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from trust.bundle import export_bundle, import_bundle, verify_bundle, write_json
from trust.keys import (
    default_key_path,
    generate_keypair,
    write_keypair,
    write_public_key,
)
from trust.private import enable_private, is_private
from trust.schema import SCHEMA_ID


def _parse_sclk(value):
    if value is None or value == "":
        return None
    try:
        if "." in str(value):
            return float(value)
        return int(value)
    except (TypeError, ValueError):
        return value


def _print_json(obj):
    print(json.dumps(obj, indent=2, sort_keys=True, default=str))


def cmd_keygen(args):
    path = Path(args.out) if args.out else default_key_path()
    keypair = generate_keypair()
    write_keypair(path, keypair)
    pub = Path(args.pub) if args.pub else path.with_suffix(".pub.json")
    write_public_key(pub, keypair)
    if getattr(args, "json", False):
        _print_json({
            "schema": "anychip.trust.keygen.v1",
            "wrote_private": str(path),
            "wrote_public": str(pub),
            "public_key_id": keypair["public_key_id"],
            "alg": keypair["alg"],
            "returned_private_material": False,
        })
        return 0
    print(f"wrote {path}")
    print(f"wrote {pub}")
    print(f"public_key_id {keypair['public_key_id']}")
    return 0


def cmd_export(args):
    if args.private:
        enable_private()
    bundle = export_bundle(
        records_path=args.records,
        samples_path=args.samples,
        device=args.device,
        sku_id=args.sku,
        sclk_stamp=_parse_sclk(args.sclk),
        sign=args.sign,
        key_path=args.key,
        private=args.private or is_private(),
        fixture=args.fixture,
        label=args.label,
    )
    if args.out:
        write_json(args.out, bundle)
        if getattr(args, "json", False):
            _print_json({
                "schema": "anychip.trust.export.v1",
                "wrote": args.out,
                "environment_hash": bundle["environment_hash"],
                "result_hash": bundle["result_hash"],
                "public_key_id": (bundle.get("signature") or {}).get(
                    "public_key_id"),
                "bundle": bundle,
            })
            return 0
        print(f"wrote {args.out}")
        print(f"environment_hash {bundle['environment_hash']}")
        print(f"result_hash {bundle['result_hash']}")
        if bundle.get("signature"):
            print(f"public_key_id {bundle['signature']['public_key_id']}")
    else:
        _print_json(bundle)
    return 0


def cmd_verify(args):
    bundle = json.loads(Path(args.bundle).read_text(encoding="utf-8"))
    verdict = verify_bundle(bundle, require_signature=not args.allow_unsigned)
    if args.json:
        _print_json(verdict)
    elif verdict["ok"]:
        print("ok")
        print(f"environment_hash {verdict['environment_hash']}")
        print(f"result_hash {verdict['result_hash']}")
        if verdict.get("public_key_id"):
            print(f"public_key_id {verdict['public_key_id']}")
    else:
        print("verify failed: " + "; ".join(verdict["problems"]),
              file=sys.stderr)
    return 0 if verdict["ok"] else 1


def cmd_import(args):
    if args.private:
        enable_private()
    out = args.out or str(Path("imported") / "last-import.json")
    stored = import_bundle(
        args.bundle, out_path=out, require_signature=not args.allow_unsigned)
    if getattr(args, "json", False):
        _print_json({
            "schema": "anychip.trust.import.v1",
            "wrote": stored.get("written"),
            "result_hash": stored.get("result_hash"),
            "imported": stored,
        })
        return 0
    print(f"wrote {stored.get('written')}")
    print(f"result_hash {stored.get('result_hash')}")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(
        prog="anychip-trust",
        description="Phase 10 signed export, verify, and import")
    ap.add_argument("--private", action="store_true",
                    help="fully local; redact serials, hostnames, usernames")
    sub = ap.add_subparsers(dest="command")

    kg = sub.add_parser("keygen", help="generate an Ed25519 submitter key")
    kg.add_argument("--out", default=None)
    kg.add_argument("--pub", default=None)
    kg.add_argument("--json", action="store_true")

    ex = sub.add_parser("export", help="export a submission bundle")
    ex.add_argument("--sign", action="store_true",
                    help="sign with the submitter Ed25519 key")
    ex.add_argument("--out", default=None)
    ex.add_argument("--records", default=None)
    ex.add_argument("--samples", default=None)
    ex.add_argument("--device", default=None)
    ex.add_argument("--sku", default=None)
    ex.add_argument("--sclk", default=None,
                    help="sclk stamp in MHz from the device hwmon")
    ex.add_argument("--key", default=None)
    ex.add_argument("--private", action="store_true")
    ex.add_argument("--fixture", action="store_true")
    ex.add_argument("--label", default=None)
    ex.add_argument("--json", action="store_true")

    vf = sub.add_parser("verify", help="verify hashes and signature")
    vf.add_argument("bundle")
    vf.add_argument("--json", action="store_true")
    vf.add_argument("--allow-unsigned", action="store_true")

    im = sub.add_parser("import", help="verify and import into the local card")
    im.add_argument("bundle")
    im.add_argument("--out", default=None)
    im.add_argument("--private", action="store_true")
    im.add_argument("--allow-unsigned", action="store_true")
    im.add_argument("--json", action="store_true")

    args = ap.parse_args(argv)
    if getattr(args, "private", False):
        enable_private()
    if args.command == "keygen":
        return cmd_keygen(args)
    if args.command == "export":
        return cmd_export(args)
    if args.command == "verify":
        return cmd_verify(args)
    if args.command == "import":
        return cmd_import(args)
    ap.print_help()
    print(f"schema {SCHEMA_ID}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
