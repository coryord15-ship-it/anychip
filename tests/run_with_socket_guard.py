#!/usr/bin/env python3
"""Run a command after installing a socket-level connect guard.

Used by Phase 10 private-mode tests to prove zero network calls.
"""
from __future__ import annotations

import runpy
import socket
import sys


def _blocked_connect(sock, address):
    raise AssertionError(f"network connect forbidden: {address!r}")


def _blocked_connect_ex(sock, address):
    raise AssertionError(f"network connect_ex forbidden: {address!r}")


def _blocked_create(address, *args, **kwargs):
    raise AssertionError(f"network create_connection forbidden: {address!r}")


def install():
    socket.socket.connect = _blocked_connect
    socket.socket.connect_ex = _blocked_connect_ex
    socket.create_connection = _blocked_create


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv:
        print("usage: run_with_socket_guard.py SCRIPT [args...]", file=sys.stderr)
        return 2
    install()
    sys.argv = argv
    runpy.run_path(argv[0], run_name="__main__")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
