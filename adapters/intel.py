"""Intel oneAPI / Level Zero adapter stub. Phase 1 records the wall."""
from adapters.stub import StubAdapter


class IntelAdapter(StubAdapter):
    name = "intel"
    vendor = "intel"
    stub_reason = (
        "Intel oneAPI/Level Zero adapter is not implemented; this is a "
        "recorded wall, not a missing device claim"
    )
