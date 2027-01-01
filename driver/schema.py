"""Typed JSON-schema inputs for MCP tools and the --json CLI."""
from __future__ import annotations

AGENT_PROPS = {
    "agent_name": {
        "type": "string",
        "description": "Caller-declared agent name (Claude, Grok, Gemini, ...)",
    },
    "agent_version": {
        "type": "string",
        "description": "Caller-declared agent version",
    },
}

INVENTORY_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        **AGENT_PROPS,
        "fixtures": {
            "type": "string",
            "description": "Inventory fixture JSON labelled FIXTURE DATA",
        },
        "device": {"type": "string", "description": "stable id or alias"},
        "device_class": {
            "type": "string",
            "description": "cpu, gpu, igpu, dgpu, npu, soc-unified, other",
        },
        "system": {"type": "boolean", "default": False},
        "concurrent": {"type": "boolean", "default": False},
        "dry_run": {"type": "boolean", "default": True},
    },
}

PLAN_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        **AGENT_PROPS,
        "catalog": {
            "type": "string",
            "enum": [
                "fake", "planned", "questions", "dtype-matrix", "ai-boxes",
                "gpu-probes", "platform-probes",
            ],
            "default": "planned",
        },
        "out": {"type": "string"},
        "seed": {"type": "integer", "default": 1},
        "fixtures": {"type": "string"},
        "device": {"type": "string"},
        "device_class": {"type": "string"},
        "system": {"type": "boolean", "default": False},
        "include_axes": {
            "type": "boolean",
            "default": True,
            "description": "Include questions, dtype-matrix, and ai-boxes counts",
        },
    },
}

RUN_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        **AGENT_PROPS,
        "catalog": {
            "type": "string",
            "default": "fake",
        },
        "out": {"type": "string"},
        "seed": {"type": "integer", "default": 1},
        "dry_run": {
            "type": "boolean",
            "default": True,
            "description": "Default true. Live needs live=true.",
        },
        "live": {
            "type": "boolean",
            "default": False,
            "description": "Explicit live opt-in. Default false.",
        },
        "plan_only": {"type": "boolean", "default": False},
        "stop_after": {"type": "integer"},
        "allow_destructive": {"type": "boolean", "default": False},
        "confirmation_token": {
            "type": "string",
            "description": "One-time human code from `anychip confirm`",
        },
        "fixtures": {"type": "string"},
        "device": {"type": "string"},
        "family": {"type": "string"},
    },
}

REPORT_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        **AGENT_PROPS,
        "device": {"type": "string"},
        "system": {"type": "boolean", "default": False},
        "fixtures": {"type": "string"},
        "inventory_fixtures": {"type": "string"},
        "out": {"type": "string"},
    },
}

VERIFY_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        **AGENT_PROPS,
        "bundle": {"type": "string", "description": "Path to a submission bundle"},
        "records": {"type": "string", "description": "Path to records JSON"},
        "claim": {
            "type": "object",
            "description": "Attribution claim: hwmon, pci, hip_index, drm_card",
        },
        "inventory_fixtures": {"type": "string"},
        "allow_unsigned": {"type": "boolean", "default": False},
    },
}

SUBMIT_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        **AGENT_PROPS,
        "out": {"type": "string"},
        "records": {"type": "string"},
        "samples": {"type": "string"},
        "device": {"type": "string"},
        "sku": {"type": "string"},
        "sclk": {},
        "key": {
            "type": "string",
            "description": "Path to the local Ed25519 key file. Never returned.",
        },
        "sign": {"type": "boolean", "default": True},
        "private": {"type": "boolean", "default": False},
        "fixture": {"type": "boolean", "default": False},
        "label": {"type": "string"},
    },
}

IDS_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        **AGENT_PROPS,
        "query": {"type": "string"},
        "platform": {"type": "string"},
        "offline": {"type": "boolean", "default": True},
        "fixtures": {"type": "string"},
        "inventory": {"type": "boolean", "default": False},
        "inventory_fixtures": {"type": "string"},
    },
}

FIXPACK_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        **AGENT_PROPS,
        "finding_id": {"type": "string"},
        "list": {"type": "boolean", "default": False},
        "out": {"type": "string"},
    },
}

CHIP_INIT_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        **AGENT_PROPS,
        "device": {"type": "string"},
        "fixtures": {"type": "string"},
        "dry_run": {"type": "boolean", "default": False},
    },
}

COVERAGE_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        **AGENT_PROPS,
        "chip_id": {"type": "string"},
    },
    "required": ["chip_id"],
}

VALIDATE_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        **AGENT_PROPS,
        "chip": {"type": "string"},
        "base": {"type": "string"},
    },
}

COMPARE_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        **AGENT_PROPS,
        "chip_id": {"type": "string"},
        "device": {"type": "string"},
        "fixture": {
            "type": "string",
            "description": "FIXTURE DATA bundle; never copied under chips/",
        },
        "write_suggestions": {
            "type": "boolean",
            "default": False,
            "description": (
                "Write A/B proposals into the chip SETTINGS-AND-SUGGESTIONS.md"
            ),
        },
    },
}

DEPS_CHECK_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        **AGENT_PROPS,
        "fixture": {
            "type": "string",
            "description": "FIXTURE DATA environment; never copied under chips/",
        },
    },
}

DEPS_INSTALL_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        **AGENT_PROPS,
        "fixture": {"type": "string"},
        "dry_run": {"type": "boolean", "default": True},
        "live": {
            "type": "boolean",
            "default": False,
            "description": "Explicit live opt-in. Default false. No sudo/network without this.",
        },
    },
}

TOOL_SCHEMAS = {
    "inventory": INVENTORY_SCHEMA,
    "plan": PLAN_SCHEMA,
    "run": RUN_SCHEMA,
    "report": REPORT_SCHEMA,
    "verify": VERIFY_SCHEMA,
    "submit": SUBMIT_SCHEMA,
    "ids_resolve": IDS_SCHEMA,
    "fixpack": FIXPACK_SCHEMA,
    "chip_init": CHIP_INIT_SCHEMA,
    "coverage": COVERAGE_SCHEMA,
    "validate": VALIDATE_SCHEMA,
    "compare": COMPARE_SCHEMA,
    "deps_check": DEPS_CHECK_SCHEMA,
    "deps_install": DEPS_INSTALL_SCHEMA,
}

TOOL_DESCRIPTIONS = {
    "inventory": (
        "Enumerate every chip. Select per-chip, by class, or whole system. "
        "Dry-run planning is the default."
    ),
    "plan": (
        "Scheduler dry-run for any catalog: planned, questions, "
        "dtype-matrix, ai-boxes. Returns planned cells and axis counts."
    ),
    "run": (
        "Run the battery. Dry-run is the default. Live needs live=true. "
        "Destructive tests need a human-confirmation token."
    ),
    "report": "Per-chip silicon report card or system cards.",
    "verify": (
        "Verify a bundle or records: signature, attribution, and "
        "tops_v1 counting_basis."
    ),
    "submit": (
        "Sign with the local Phase 10 Ed25519 key and write a submission "
        "bundle. Keys never leave the PC. Nothing is posted."
    ),
    "ids_resolve": "Allowlisted ID lookup. Offline FIXTURE snapshots in CI.",
    "fixpack": "Generate a DRAFT fix pack. Never posts upstream.",
    "chip_init": (
        "Scaffold chips/<vendor>/<chip-id>/ from inventory. If the chip "
        "folder exists, only add records/<unit-id>/ and return coverage. "
        "Read LEARNING.md and chips/LAYOUT.json first."
    ),
    "coverage": (
        "Coverage summary for a known chip: done families, missing/"
        "UNVERIFIED items, gaps plus confirmation subset, optional rerun-all."
    ),
    "validate": (
        "Run the same data-validate checks as CI on chips/ records."
    ),
    "compare": (
        "Clock-normalized comparison across units for one chip. Keeps "
        "every unit. Reports settings-explained vs silicon spread, "
        "best-known configs with correlation/confirmed labels, and "
        "single-setting A/B proposals. Correlation is not cause."
    ),
    "deps_check": (
        "C6 dependency check: presence and version against the pinned "
        "manifest. Inventory only; no install."
    ),
    "deps_install": (
        "C6 gap-only install plan. Dry-run is the default. Live needs "
        "live=true. Does not float pins or use sudo/network in this tree."
    ),
}
