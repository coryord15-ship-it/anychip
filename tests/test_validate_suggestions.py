"""CPU-only check that SUGGESTIONS.md follows the living-roadmap template."""
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "validate_suggestions.py"


def _load():
    spec = importlib.util.spec_from_file_location("validate_suggestions", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_repo_suggestions_file_matches_template():
    mod = _load()
    errors = mod.validate_path(ROOT / "SUGGESTIONS.md")
    assert errors == [], errors


def test_empty_sections_are_valid():
    mod = _load()
    text = """# Box

## Open proposals

_None yet._

## Accepted

_None yet._

## Declined

_None yet._
"""
    assert mod.validate_text(text) == []


def test_open_entry_requires_all_fields():
    mod = _load()
    text = """# Box

## Open proposals

### Missing fields

- **Title:** Missing fields
- **Proposer:** tester

## Accepted

_None yet._

## Declined

_None yet._
"""
    errors = mod.validate_text(text)
    assert errors
    assert any("Date" in e for e in errors)


def test_complete_open_entry_passes():
    mod = _load()
    text = """# Box

## Open proposals

### Probe widget throughput

- **Title:** Probe widget throughput
- **Proposer:** example-agent
- **Date:** 2027-01-01
- **What to probe/build/emulate:** measure widget ops/s
- **Matrix axes:** gfx1201, INT8
- **Why it's valuable:** fills an unverified matrix cell
- **Which phase it fits:** 13
- **Evidence/links:** none yet

## Accepted

_None yet._

## Declined

_None yet._
"""
    assert mod.validate_text(text) == []


def test_declined_entry_requires_reason():
    mod = _load()
    text = """# Box

## Open proposals

_None yet._

## Accepted

_None yet._

## Declined

### Old idea

- **Title:** Old idea
- **Proposer:** example-agent
- **Date:** 2027-01-01
- **What to probe/build/emulate:** something
- **Matrix axes:** n/a
- **Why it's valuable:** n/a
- **Which phase it fits:** new
- **Evidence/links:** none yet
"""
    errors = mod.validate_text(text)
    assert any("Reason" in e for e in errors)
