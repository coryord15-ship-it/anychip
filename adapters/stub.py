"""Shared stub for adapters that are not implemented yet.

A stub still implements the interface. Every call records a wall with
the reason; it does not raise and it does not use BLOCKED.
"""
from adapters.base import Adapter, ok_result, wall_result


class StubAdapter(Adapter):
    implemented = False
    stub_reason = "not implemented"

    def enumerate_devices(self):
        wall = self.adapter_wall(self.stub_reason, path=self.name)
        return ok_result(
            adapter=self.name,
            vendor=self.vendor,
            payload={
                "devices": [],
                "walls": [wall],
            },
            evidence=self.stub_reason,
        )

    def _wall(self, device_id, method):
        return wall_result(
            adapter=self.name,
            vendor=self.vendor,
            device=device_id,
            reason=f"{self.stub_reason} ({method})",
            path=self.name,
        )

    def read_identity(self, device_id):
        return self._wall(device_id, "read_identity")

    def read_sensors(self, device_id):
        return self._wall(device_id, "read_sensors")

    def compile_and_run_probe(self, device_id, probe=None):
        return self._wall(device_id, "compile_and_run_probe")

    def list_isa(self, device_id):
        return self._wall(device_id, "list_isa")
