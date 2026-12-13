"""answers.py — user-supplied library locations, config file only.

the project owner's ruling (Dec 11, 2026): when a tool cannot find a library it may
consult a config file of answers the user wrote down ahead of time —
it must NEVER prompt interactively. A verdict built on an answer says
so in its evidence ("user-supplied config: <path>"); an answer whose
path no longer exists is reported stale and the verdict stays UNKNOWN.

File format (JSON):
  {"libraries": {
      "rocblas":   {"install": "/home/user/rocblas-gfx1036-install"},
      "rocsparse": {"path": "/somewhere/lib/librocsparse.so"}}}
"install" is a root with the stock layout (<root>/lib/<lib>/...);
"path" is a shared-object file, or a directory treated as a root.

Lookup order: explicit path argument, $AMD_TOOLS_ANSWERS,
library_answers.json alongside this module,
~/.config/amd-tools/library_answers.json. First readable file wins;
no file (or a broken one) means no answers — never a crash.
"""
import json
import os


def candidate_paths(explicit=None):
    paths = []
    if explicit:
        paths.append(explicit)
    env = os.environ.get("AMD_TOOLS_ANSWERS")
    if env:
        paths.append(env)
    paths.append(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                              "library_answers.json"))
    paths.append(os.path.expanduser("~/.config/amd-tools/library_answers.json"))
    return paths


def load_answers(explicit=None):
    for p in candidate_paths(explicit):
        try:
            with open(p) as f:
                data = json.load(f)
            if isinstance(data, dict):
                data["_source"] = p
                return data
        except (OSError, ValueError):
            continue
    return {}


def answer_for(answers, library):
    libs = (answers or {}).get("libraries") or {}
    a = libs.get(library)
    return a if isinstance(a, dict) else None


def install_root(answer):
    """Usable install root from an answer: 'install', or 'path' if a dir."""
    if not answer:
        return None
    if answer.get("install"):
        return answer["install"]
    p = answer.get("path")
    if p and os.path.isdir(p):
        return p
    return None


def so_path(answer, lib_file):
    """Shared-object path from an answer: 'path' if it is a file, else
    <install root>/lib/<lib_file> (which may not exist — caller checks)."""
    if not answer:
        return None
    p = answer.get("path")
    if p and os.path.isfile(p):
        return p
    root = install_root(answer)
    if root:
        return os.path.join(root, "lib", lib_file)
    return None
