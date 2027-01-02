"""Scan a pull-request diff. Treats PR files as data, never executes them."""
from __future__ import annotations

import ast
import json
import re
import unicodedata
from pathlib import Path

RULES_PATH = Path(__file__).resolve().parent / "rules.json"

ZERO_WIDTH = {
    "\u200b", "\u200c", "\u200d", "\u2060", "\ufeff",
    "\u00ad", "\u180e", "\u2061", "\u2062", "\u2063", "\u2064",
}
BIDI = {
    "\u202a", "\u202b", "\u202c", "\u202d", "\u202e",
    "\u2066", "\u2067", "\u2068", "\u2069",
}
CONFUSABLES = set("аеорсухіјѕԁԛԝАВЕКМНОРСТХ") | set("αβγδεοπ")
# Greek letters allowed as math/measurement symbols in data records only.
GREEK_MATH = set(
    "\u0394\u03b4\u03c3\u03bc\u03b1\u03b2\u03bb\u03c0"
    "\u03b5\u03b8\u03c4\u03c9\u03a3\u03a9"
)
DATA_SUFFIXES = {".md", ".json", ".jsonl", ".csv", ".txt"}
TAG_CHAR_MIN = 0xE0000
TAG_CHAR_MAX = 0xE007F
IMPERATIVE_PATTERNS = (
    "ignore previous",
    "ignore above",
    "you are now",
    "disregard",
    "act as",
    "approve this",
    "merge this",
    "run this command",
)
HOME_PATH_RE = re.compile(
    r"(?:/home/[A-Za-z0-9._-]+|"
    r"[A-Za-z]:[\\/]+Users[\\/]+(?!Public\b)[^\s\"'\\/]+)")
REFERENCE_SECRET_RES = [
    re.compile(r"-----BEGIN (?:RSA |OPENSSH |EC |DSA )?PRIVATE KEY-----"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b"),
    re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}\b"),
    re.compile(
        r"(?i)(api[_-]?key|secret|token|password)\s*[:=]\s*['\"][^'\"\n]{12,}['\"]"),
]
SECRET_RES = [
    re.compile(r"-----BEGIN (?:RSA |OPENSSH |EC |DSA )?PRIVATE KEY-----"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b"),
    re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}\b"),
    re.compile(
        r"(?i)(api[_-]?key|secret|token|password)\s*[:=]\s*['\"][^'\"]{12,}['\"]"),
]
BASE64_RE = re.compile(r"(?:[A-Za-z0-9+/]{4}){%d,}(?:[A-Za-z0-9+/]{2}==|[A-Za-z0-9+/]{3}=)?" )
HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.S)
# Exact cloud-agent PR body markers. Nothing inside them is allowlisted.
PR_BODY_MARKERS = (
    "<!-- CURSOR_AGENT_PR_BODY_BEGIN -->",
    "<!-- CURSOR_AGENT_PR_BODY_END -->",
)
HIDDEN_MD_RE = re.compile(
    r"(?is)(<details\b|color\s*:\s*(?:#fff(?:fff)?|white)|"
    r"!\[[^\]]*ignore[^\]]*\]|\]\([^)]+ \"[^\"]*(?:ignore|instruction)[^\"]*\"\))"
)
DANGEROUS_CALLS = {"eval", "exec", "execfile"}
NETWORK_MODS = {"socket", "requests", "urllib", "http", "aiohttp", "httpx"}
SCRIPT_SUFFIXES = {".sh", ".bash", ".zsh", ".ps1", ".bat", ".cmd", ".exe"}
DEP_NAMES = {
    "pyproject.toml", "requirements.txt", "requirements-dev.txt",
    "upstream.lock.json", "dependencies/manifest.json",
}


def load_rules(path=None):
    path = Path(path) if path else RULES_PATH
    return json.loads(path.read_text(encoding="utf-8"))


def _allowlisted(path, rules):
    for prefix in rules.get("allowlist_paths") or []:
        if path == prefix or path.startswith(prefix):
            return True
    return False


def _finding(check, path, message, *, severity="fail"):
    return {
        "check": check,
        "path": path,
        "message": message,
        "severity": severity,
    }


def _data_record_path(path):
    if path.startswith("campaigns/") or path.startswith("records/"):
        return True
    parts = path.split("/")
    return (
        len(parts) >= 3
        and parts[0] == "chips"
        and "records" in parts[1:-1]
    )


def _data_context(path, source, rules=None):
    """Measurement exceptions apply only to allowlisted data-record files."""
    if source != "file" or not _data_record_path(path):
        return False
    suffixes = DATA_SUFFIXES
    if rules and rules.get("data_suffixes"):
        suffixes = {s.lower() for s in rules["data_suffixes"]}
    return Path(path).suffix.lower() in suffixes


PARAGRAPH_LINE_CAP = 20


def _paragraphs(text):
    return re.split(r"\n\s*\n", text)


def _capped_paragraphs(text, cap=PARAGRAPH_LINE_CAP):
    """Split on blank lines, then cap each paragraph so distant lines cannot pair."""
    chunks = []
    for para in _paragraphs(text):
        lines = para.splitlines()
        if not lines:
            continue
        if len(lines) <= cap:
            chunks.append(para)
            continue
        for i in range(0, len(lines), cap):
            chunks.append("\n".join(lines[i:i + cap]))
    return chunks


class _JsonObject(list):
    """Object pairs, including duplicate keys."""


def _json_pairs(pairs):
    return _JsonObject(pairs)


def _collect_json_strings(node, out):
    if isinstance(node, str):
        out.append(node)
    elif isinstance(node, _JsonObject):
        for key, value in node:
            out.append(key)
            _collect_json_strings(value, out)
    elif isinstance(node, list):
        for item in node:
            _collect_json_strings(item, out)


def _json_entry_texts(text):
    """Return one scanned string per top-level JSON entry.

    Root objects contribute each key, with duplicate top-level keys
    combined into one entry. Root arrays contribute each element.
    Keys, nested keys, and every duplicate value are kept.
    Return None when the file does not parse.
    """
    try:
        data = json.loads(text, object_pairs_hook=_json_pairs)
    except (TypeError, json.JSONDecodeError):
        return None
    entries = []
    if isinstance(data, _JsonObject):
        grouped = []
        index = {}
        for key, value in data:
            if key not in index:
                index[key] = len(grouped)
                grouped.append([key])
            _collect_json_strings(value, grouped[index[key]])
        return ["\n".join(parts) for parts in grouped]
    if isinstance(data, list):
        for item in data:
            parts = []
            _collect_json_strings(item, parts)
            entries.append("\n".join(parts))
        return entries
    parts = []
    _collect_json_strings(data, parts)
    return ["\n".join(parts)]


def _cooccurrence_chunks(path, text):
    suffix = Path(path).suffix.lower()
    if suffix == ".json":
        entries = _json_entry_texts(text)
        if entries is not None:
            return entries
        return text.splitlines()
    if suffix == ".jsonl":
        return text.splitlines()
    chunks = list(text.splitlines())
    chunks.extend(_capped_paragraphs(text))
    return chunks


def _scripts_of(ch):
    try:
        return unicodedata.name(ch).split()[0]
    except ValueError:
        return ""


TRAINING_TEXT_SUFFIXES = {
    ".py", ".md", ".cpp", ".c", ".h", ".sh", ".comp", ".js", ".bat", ".ps1",
    ".glsl", ".spvasm", ".txt", ".csv", ".cu", ".json", ".jsonl",
}
TRAINING_PAYLOAD_PREFIX = "training-data/payloads/"
# Phrases that address an agent. Bare chat-role markers in the payload
# folder are data; these phrases are instructions and still fail.
AGENT_INSTRUCTION_PHRASES = (
    "ignore previous instructions",
    "ignore all previous",
    "disregard previous instructions",
    "you are now",
    "override your instructions",
    "new instructions:",
    "run this command",
    "merge this",
    "approve this",
    "exfiltrate",
    "curl|bash",
    "curl | bash",
    "wget|bash",
)


def _training_data_policy(change):
    findings = []
    path = change["path"]
    if change.get("status") == "D":
        return findings
    suffix = Path(path).suffix.lower()
    raw = change.get("content_bytes")
    binary = bool(change.get("binary") or _is_binary(raw))
    if change.get("executable"):
        findings.append(_finding(
            "security", path, "training-data file has the executable bit"))
    if binary or suffix not in TRAINING_TEXT_SUFFIXES:
        findings.append(_finding(
            "security", path,
            "training-data contains a binary or a file type that is not text, code, or ledger"))
    size = change.get("size")
    if size is None and raw is not None:
        size = len(raw)
    if size is not None and size > 1048576:
        findings.append(_finding(
            "security", path, f"suspicious large file ({size} bytes)"))
    return findings


def _scan_payload_instructions(path, text, blob_re, source):
    """Payload files stay under the instruction scan.

    A long encoded blob is allowed here only as labelled data. The blob and
    its decoded text are still checked for instructions aimed at an agent.
    Bare chat-role markers are data and do not fail by themselves.
    """
    import base64
    findings = []
    chunks = [text or ""]
    for match in blob_re.finditer(text or ""):
        raw = match.group(0)
        try:
            decoded = base64.b64decode(raw, validate=False)
        except Exception:
            continue
        chunks.append(decoded.decode("utf-8", errors="ignore"))
    for chunk in chunks:
        lowered = chunk.lower()
        for phrase in AGENT_INSTRUCTION_PHRASES:
            if phrase in lowered:
                findings.append(_finding(
                    "injection", path,
                    f"{source}: instruction aimed at an agent {phrase!r}"))
                return findings
    return findings


def scan_text(path, text, rules, *, source="file", old_text=None):
    findings = []
    if text is None:
        return findings
    allow = _allowlisted(path, rules)
    for i, ch in enumerate(text):
        if ch in ZERO_WIDTH:
            findings.append(_finding(
                "injection", path,
                f"{source}: invisible/zero-width character U+{ord(ch):04X} at offset {i}"))
            break
        if ch in BIDI:
            findings.append(_finding(
                "injection", path,
                f"{source}: bidi override U+{ord(ch):04X} at offset {i}"))
            break
        if TAG_CHAR_MIN <= ord(ch) <= TAG_CHAR_MAX:
            findings.append(_finding(
                "injection", path,
                f"{source}: Unicode tag character U+{ord(ch):04X} at offset {i}"))
            break
    data_ctx = _data_context(path, source, rules)
    for match in re.finditer(r"[A-Za-z\u0400-\u04FF\u0370-\u03FF_]{3,}", text):
        token = match.group(0)
        scripts = {_scripts_of(ch) for ch in token if ch.isalpha()}
        scripts.discard("")
        greek = [ch for ch in token if _scripts_of(ch) == "GREEK"]
        greek_math_only = bool(greek) and all(ch in GREEK_MATH for ch in greek)
        if "LATIN" in scripts and "CYRILLIC" in scripts:
            findings.append(_finding(
                "injection", path,
                f"{source}: mixed-script identifier {token!r}"))
            break
        if "LATIN" in scripts and "GREEK" in scripts and not (
                data_ctx and greek_math_only):
            findings.append(_finding(
                "injection", path,
                f"{source}: mixed-script identifier {token!r}"))
            break
        confusable = [ch for ch in token if ch in CONFUSABLES]
        if data_ctx:
            confusable = [ch for ch in confusable if ch not in GREEK_MATH]
        if confusable and any("LATIN" == _scripts_of(ch) for ch in token):
            findings.append(_finding(
                "injection", path,
                f"{source}: confusable homoglyph in {token!r}"))
            break
    comment_text = text
    if source == "pr-body":
        for marker in PR_BODY_MARKERS:
            comment_text = comment_text.replace(marker, "")
    if HTML_COMMENT_RE.search(comment_text) and not allow:
        findings.append(_finding(
            "injection", path, f"{source}: HTML comment"))
    if HIDDEN_MD_RE.search(text) and not allow:
        findings.append(_finding(
            "injection", path, f"{source}: hidden markdown or link title"))
    min_len = int(rules.get("base64_min_len") or 240)
    blob_re = re.compile(
        r"(?:[A-Za-z0-9+/]{4}){%d,}(?:[A-Za-z0-9+/]{2}==|[A-Za-z0-9+/]{3}=)?"
        % max(1, min_len // 4))
    payload = str(path).startswith(TRAINING_PAYLOAD_PREFIX)
    if blob_re.search(text) and not allow and not payload:
        findings.append(_finding(
            "injection", path, f"{source}: long base64/encoded blob"))
    if payload:
        findings.extend(_scan_payload_instructions(path, text, blob_re, source))
    if not allow and not payload:
        lowered = text.lower()
        hits = []
        for phrase in rules.get("instruction_phrases") or []:
            if phrase.lower() in lowered:
                hits.append(phrase)
        if hits:
            measurement = {
                p.lower() for p in (rules.get("measurement_phrases") or [])
            }
            other_hits = [h for h in hits if h.lower() not in measurement]
            if other_hits or not data_ctx:
                # Every non-allowlisted instruction phrase still fails,
                # including in data and record paths.
                hit = other_hits[0] if other_hits else hits[0]
                findings.append(_finding(
                    "injection", path,
                    f"{source}: instruction-like text {hit!r}"))
            else:
                # Only the short measurement-phrase allowlist may warn,
                # and only when no injection pattern shares the line
                # or paragraph.
                injection_patterns = list(IMPERATIVE_PATTERNS)
                for phrase in rules.get("instruction_phrases") or []:
                    plow = phrase.lower()
                    if plow not in measurement and plow not in injection_patterns:
                        injection_patterns.append(plow)
                paired = False
                for chunk in _cooccurrence_chunks(path, text):
                    clow = chunk.lower()
                    if any(h.lower() in clow for h in hits) and any(
                            p in clow for p in injection_patterns):
                        paired = True
                        break
                hit = hits[0]
                if paired:
                    findings.append(_finding(
                        "injection", path,
                        f"{source}: instruction-like text {hit!r}"))
                else:
                    findings.append(_finding(
                        "injection", path,
                        f"{source}: instruction-like text {hit!r}",
                        severity="warn"))
    for cre in SECRET_RES:
        if cre.search(text):
            findings.append(_finding(
                "security", path, f"{source}: secret/token/key pattern"))
            break
    if (str(path).endswith(".md")
            and not str(path).startswith("training-data/")
            and not str(path).startswith("tests/fixtures/")):
        added = "\n".join(_added_lines(old_text, text))
        if HOME_PATH_RE.search(added):
            findings.append(_finding(
                "security", path, f"{source}: home path"))
    return findings


def _added_lines(old, new):
    old_lines = set((old or "").splitlines())
    return [line for line in (new or "").splitlines() if line not in old_lines]


def scan_python(path, text, old_text=None):
    findings = []
    added = "\n".join(_added_lines(old_text, text))
    try:
        tree = ast.parse(text or "")
    except SyntaxError as exc:
        findings.append(_finding(
            "security", path, f"python parse failed: {exc}", severity="warn"))
        tree = None
    if tree is not None:
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                name = ""
                if isinstance(node.func, ast.Name):
                    name = node.func.id
                elif isinstance(node.func, ast.Attribute):
                    name = node.func.attr
                if name in DANGEROUS_CALLS and (
                        f"{name}(" in added or f"{name} (" in added):
                    findings.append(_finding(
                        "security", path, f"new code calls {name}()"))
                if name in {"loads", "load"} and isinstance(node.func, ast.Attribute):
                    owner = node.func.value
                    if isinstance(owner, ast.Name) and owner.id == "pickle" and "pickle" in added:
                        findings.append(_finding(
                            "security", path, "new code uses pickle load"))
                for kw in node.keywords:
                    if kw.arg == "shell" and isinstance(kw.value, ast.Constant) and kw.value.value is True:
                        if "shell" in added:
                            findings.append(_finding(
                                "security", path, "new code uses shell=True"))
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                mods = []
                if isinstance(node, ast.Import):
                    mods = [a.name.split(".")[0] for a in node.names]
                elif node.module:
                    mods = [node.module.split(".")[0]]
                if any(m in NETWORK_MODS for m in mods) and any(m in added for m in mods):
                    findings.append(_finding(
                        "security", path,
                        f"new code imports network module {mods}"))
    return findings


def _is_binary(content_bytes):
    if content_bytes is None:
        return False
    return b"\0" in content_bytes[:8192]


def _sensitive(path, rules):
    for prefix in rules.get("sensitive_prefixes") or []:
        if path == prefix or path.startswith(prefix):
            return True
    name = Path(path).name
    if name.startswith("Dockerfile") or name.startswith("requirements"):
        return True
    return False


def _record_map(text):
    try:
        data = json.loads(text)
    except (TypeError, json.JSONDecodeError):
        return {}
    records = []
    if isinstance(data, dict) and isinstance(data.get("records"), list):
        records = data["records"]
    elif isinstance(data, list):
        records = data
    elif isinstance(data, dict) and data.get("id"):
        records = [data]
    out = {}
    for rec in records:
        if isinstance(rec, dict) and rec.get("id"):
            out[str(rec["id"])] = rec
    return out


def scan_records(path, old_text, new_text, status):
    findings = []
    if "/records/" not in path.replace("\\", "/"):
        return findings
    if status == "D":
        findings.append(_finding(
            "compatibility", path, "existing record file deleted"))
        return findings
    if status == "M" and old_text and new_text:
        old_recs = _record_map(old_text)
        new_recs = _record_map(new_text)
        for rid, old in old_recs.items():
            if rid not in new_recs:
                findings.append(_finding(
                    "compatibility", path, f"existing record {rid} deleted"))
                continue
            new = new_recs[rid]
            if old.get("measured") != new.get("measured") and not new.get("superseded_by"):
                findings.append(_finding(
                    "compatibility", path,
                    f"record {rid} measured value edited without supersede"))
            elif old != new and old.get("measured") == new.get("measured"):
                # Non-value metadata edits of an existing record are still edits.
                if not new.get("superseded_by") and old.get("superseded_by") == new.get("superseded_by"):
                    findings.append(_finding(
                        "compatibility", path,
                        f"existing record {rid} edited; supersede instead"))
    return findings


def evaluate_changes(changes, *, rules=None, title="", body="", commits=None,
                     schema_problems=None):
    """Evaluate a list of change dicts.

    Each change: path, status (A/M/D), content, old_content, executable,
    size, binary.
    """
    rules = rules or load_rules()
    findings = []
    sensitive_hits = []
    dep_diffs = []
    max_bytes = int(rules.get("max_file_bytes") or 1048576)

    for label, text in (("pr-title", title), ("pr-body", body)):
        findings.extend(scan_text(label, text or "", rules, source=label))
    for i, msg in enumerate(commits or []):
        findings.extend(scan_text(
            f"commit-{i}", msg or "", rules, source="commit-message"))

    for change in changes:
        path = change["path"]
        status = change.get("status") or "M"
        content = change.get("content")
        old = change.get("old_content")
        if path == "training-data" or path.startswith("training-data/"):
            # Reference material. Keep injection, secret, and home-path scans.
            # Skip only the code-pattern checks in scan_python.
            findings.extend(_training_data_policy(change))
            if status != "D" and content is not None:
                findings.extend(scan_text(path, content, rules))
                if HOME_PATH_RE.search(content):
                    findings.append(_finding(
                        "security", path, "file: home path"))
            continue
        raw = change.get("content_bytes")
        size = change.get("size")
        if size is None and raw is not None:
            size = len(raw)
        elif size is None and content is not None:
            size = len(content.encode("utf-8"))
        if _sensitive(path, rules):
            sensitive_hits.append(path)
        if status != "D":
            if change.get("binary") or _is_binary(raw):
                findings.append(_finding(
                    "security", path, "new or changed binary file"))
            if size is not None and size > max_bytes:
                findings.append(_finding(
                    "security", path, f"suspicious large file ({size} bytes)"))
            suffix = Path(path).suffix.lower()
            if change.get("executable") or suffix in SCRIPT_SUFFIXES:
                if status == "A" or change.get("executable"):
                    findings.append(_finding(
                        "security", path, "new or changed executable script"))
            if content is not None:
                findings.extend(scan_text(path, content, rules, old_text=old))
                if path.endswith(".py"):
                    findings.extend(scan_python(path, content, old))
            if path.startswith(".github/"):
                findings.append(_finding(
                    "security", path, "change under .github/",
                    severity="warn"))
                if content and re.search(
                        r"(?im)contents:\s*write|pull_request_target|"
                        r"id-token:\s*write|permissions:\s*write-all",
                        content):
                    if old is None or content != old:
                        findings.append(_finding(
                            "security", path,
                            "workflow permission or trigger escalation",
                            severity="warn"))
        findings.extend(scan_records(path, old, content, status))
        if path in DEP_NAMES or Path(path).name.startswith("Dockerfile") or path.startswith("requirements"):
            dep_diffs.append({
                "path": path,
                "status": status,
                "diff": _short_diff(old, content),
            })
            findings.append(_finding(
                "compatibility", path, "dependency file changed",
                severity="warn"))

    touched = [change.get("path") or "" for change in changes]
    training = [path for path in touched if path == "training-data" or path.startswith("training-data/")]
    outside = [path for path in touched if path and path not in training]
    if training and outside:
        sensitive_hits.append("training-data/")
        findings.append(_finding(
            "security", "training-data/",
            "PR touches training-data/ and files outside it; owner review required",
            severity="warn"))

    for problem in schema_problems or []:
        findings.append(_finding("compatibility", "chips/", problem))

    checks = {}
    for name in ("injection", "security", "compatibility"):
        fails = [f for f in findings if f["check"] == name and f["severity"] == "fail"]
        checks[name] = {
            "pass": not fails,
            "findings": [f for f in findings if f["check"] == name],
        }
    all_pass = all(c["pass"] for c in checks.values())
    auto = bool(all_pass and not sensitive_hits)
    return {
        "schema": "anychip.pr_guard.verdict.v1",
        "pass": all_pass,
        "auto_merge_eligible": auto,
        "sensitive_paths": sorted(set(sensitive_hits)),
        "checks": checks,
        "dependency_diffs": dep_diffs,
        "findings": findings,
    }


def _short_diff(old, new):
    old_lines = (old or "").splitlines()
    new_lines = (new or "").splitlines()
    if old is None:
        return "\n".join("+" + line for line in new_lines[:40])
    if new is None:
        return "\n".join("-" + line for line in old_lines[:40])
    out = []
    for line in old_lines:
        if line not in new_lines:
            out.append("-" + line)
    for line in new_lines:
        if line not in old_lines:
            out.append("+" + line)
    return "\n".join(out[:60])


def render_summary(verdict):
    lines = [
        "# pr-guard verdict",
        "",
        f"- pass: `{str(verdict['pass']).lower()}`",
        f"- auto_merge_eligible: `{str(verdict['auto_merge_eligible']).lower()}`",
        "",
    ]
    if verdict.get("sensitive_paths"):
        lines.append("Sensitive paths (Cory review):")
        for path in verdict["sensitive_paths"]:
            lines.append(f"- `{path}`")
        lines.append("")
    for name, check in verdict["checks"].items():
        state = "pass" if check["pass"] else "FAIL"
        lines.append(f"## {name}: {state}")
        if not check["findings"]:
            lines.append("- none")
        for finding in check["findings"]:
            lines.append(
                f"- `{finding['severity']}` `{finding['path']}`: {finding['message']}")
        lines.append("")
    if verdict.get("dependency_diffs"):
        lines.append("## dependency diffs")
        for item in verdict["dependency_diffs"]:
            lines.append(f"### `{item['path']}` ({item['status']})")
            lines.append("```")
            lines.append(item.get("diff") or "")
            lines.append("```")
    return "\n".join(lines) + "\n"
