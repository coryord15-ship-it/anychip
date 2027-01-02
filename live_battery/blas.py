"""BLAS backend and hipBLASLt workspace stamps for live GEMM cells.

PyTorch reads HIPBLASLT_WORKSPACE_SIZE in KiB. A workspace under 4 MiB
lets hipBLASLt drop kernels (MAX_WORKSPACE_BYTES eligibility). The live
child raises an unset or smaller value to 32 MiB before torch runs.
"""
from __future__ import annotations

import os

# PyTorch HIPBLASLT_WORKSPACE_SIZE is KiB. 32768 KiB = 32 MiB.
DEFAULT_HIPBLASLT_WORKSPACE_KIB = 32768
MIN_HIPBLASLT_WORKSPACE_KIB = 4096

WORKSPACE_ENV = (
    "HIPBLASLT_WORKSPACE_SIZE",
    "CUBLASLT_WORKSPACE_SIZE",
    "CUBLAS_WORKSPACE_CONFIG",
    "HIPBLAS_WORKSPACE_CONFIG",
    "HIPBLASLT_TUNING_USER_MAX_WORKSPACE",
)


def ensure_hipblaslt_workspace(environ=None):
    """Raise the hipBLASLt workspace to at least 32 MiB. Return the KiB value."""
    env = os.environ if environ is None else environ
    raw = env.get("HIPBLASLT_WORKSPACE_SIZE")
    current = None
    if raw not in (None, ""):
        try:
            current = int(raw)
        except ValueError:
            current = None
    if current is None or current < MIN_HIPBLASLT_WORKSPACE_KIB:
        env["HIPBLASLT_WORKSPACE_SIZE"] = str(DEFAULT_HIPBLASLT_WORKSPACE_KIB)
        return DEFAULT_HIPBLASLT_WORKSPACE_KIB
    return current


def workspace_record(environ=None):
    env = os.environ if environ is None else environ
    recorded = {name: env.get(name) for name in WORKSPACE_ENV}
    kib = None
    raw = recorded.get("HIPBLASLT_WORKSPACE_SIZE")
    if raw not in (None, ""):
        try:
            kib = int(raw)
        except ValueError:
            kib = None
    recorded["hipblaslt_workspace_kib"] = kib
    recorded["hipblaslt_workspace_bytes"] = None if kib is None else kib * 1024
    return recorded


def blas_backend(torch):
    """Preferred BLAS library, or a hipBLASLt/rocBLAS label when torch exposes one."""
    if torch is None:
        return None
    backends = getattr(torch, "backends", None)
    cuda = getattr(backends, "cuda", None) if backends is not None else None
    preferred = getattr(cuda, "preferred_blas_library", None) if cuda is not None else None
    if callable(preferred):
        try:
            value = preferred()
        except Exception as exc:
            return f"unavailable: {type(exc).__name__}: {exc}"
        text = str(value)
        lowered = text.lower()
        if "hipblaslt" in lowered or "cublaslt" in lowered:
            return "hipBLASLt" if "hip" in lowered or "blaslt" in lowered else text
        if "rocblas" in lowered or lowered in ("cublas", "blaslibrary.cublas"):
            return "rocBLAS" if "roc" in lowered else text
        return text
    version = getattr(torch, "version", None)
    hip = getattr(version, "hip", None) if version is not None else None
    if hip:
        return "hipBLASLt-or-rocBLAS"
    return None


def allow_tf32(torch):
    backends = getattr(torch, "backends", None) if torch is not None else None
    cuda = getattr(backends, "cuda", None) if backends is not None else None
    matmul = getattr(cuda, "matmul", None) if cuda is not None else None
    if matmul is None or not hasattr(matmul, "allow_tf32"):
        return None
    return bool(matmul.allow_tf32)


def blas_stamp(torch, environ=None):
    record = workspace_record(environ)
    return {
        "blas_backend": blas_backend(torch),
        "allow_tf32": allow_tf32(torch),
        "workspace": record,
        "hipblaslt_workspace_kib": record.get("hipblaslt_workspace_kib"),
    }
