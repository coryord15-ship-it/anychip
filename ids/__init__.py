"""Allowlisted ID resolver for inventory.

Unknown PCI IDs, gfx targets, CPUID family/model, and the other
platform identity keys are looked up only in the allowlisted
sources named in ids/allowlist.json. Results are provenance
'looked-up', never 'driver-reported'. Hardware facts win on
conflict. New matches are proposed as a PR diff, never auto-pushed.
CI runs offline against FIXTURE snapshots.
"""
from ids.resolve import resolve_query, resolve_inventory  # noqa: F401
