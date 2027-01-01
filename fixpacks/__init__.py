"""Fix packs: suggested software for a finding. Always drafts.

Nothing in this package posts upstream. Every generated file is marked
``DRAFT - NOT POSTED``. Live GPU runs stay the owner/Joe step.
"""
__all__ = [
    "DRAFT_MARK",
    "FINDING_TYPES",
    "generate_fixpack",
    "list_findings",
    "main",
]


def __getattr__(name):
    if name in __all__:
        from fixpacks import generate as _generate
        return getattr(_generate, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
