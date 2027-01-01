"""CUDA adapter stub. NVIDIA devices are out of scope for Phase 1."""
from adapters.stub import StubAdapter


class CudaAdapter(StubAdapter):
    name = "cuda"
    vendor = "nvidia"
    stub_reason = (
        "CUDA adapter is not implemented; this is a recorded wall, "
        "not a missing device claim"
    )
