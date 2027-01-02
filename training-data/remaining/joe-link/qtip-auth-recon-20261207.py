"""Recon ONLY: list the names/sizes/types of entries in Unsloth Studio's auth
folder. Reads NO file contents and NO values. Cory approved pulling the API
key (Dec 7, 9:19 PM); this step maps the folder layout so the pull script
can name its exact target file."""
import json
import os

AUTH_DIR = r"~\.unsloth\studio\auth"


def main():
    try:
        entries = []
        for name in sorted(os.listdir(AUTH_DIR)):
            p = os.path.join(AUTH_DIR, name)
            entries.append({
                "name": name,
                "is_dir": os.path.isdir(p),
                "size": os.path.getsize(p) if os.path.isfile(p) else None,
            })
        print(json.dumps({"ok": True, "entries": entries}))
    except Exception as e:  # noqa: BLE001
        print(json.dumps({"ok": False, "error": str(e)[:200]}))


if __name__ == "__main__":
    main()
