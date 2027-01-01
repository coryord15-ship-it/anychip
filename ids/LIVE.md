# ID resolver — live commands

CI is offline. Tests use FIXTURE snapshots under
`tests/fixtures/ids/`. Live lookup is the owner / AI-runner step
and may read only the allowlisted sources in `ids/allowlist.json`.

Each result records source URL, retrieval date, and matched text.
Provenance is `looked-up`, never `driver-reported`. Hardware facts
win on conflict, and the conflict is flagged. New matches are
written as a proposed diff against `ids/known-devices.json`.
Nothing is auto-pushed. Nothing is posted upstream.

## Offline (CI)

```bash
anychip ids resolve --offline --fixtures tests/fixtures/ids --query pci_id=1002:13ff
anychip ids resolve --offline --fixtures tests/fixtures/ids --platform apple_silicon --query hw_model=Mac15,9
anychip ids resolve --offline --inventory-fixtures tests/fixtures/inventory/unknown-gpu.json
python3 -m ids resolve --offline --fixtures tests/fixtures/ids --query gfx_target=gfx13xx
```

## Live lookup (allowlisted sources only)

```bash
anychip ids resolve --live --query pci_id=1002:744c
anychip ids resolve --live --query gfx_target=gfx1201
anychip ids resolve --live --query cpuid_family_model=25:97
anychip ids resolve --live --inventory
anychip ids resolve --live --propose-out /tmp/known-devices.proposed.json
```

`--propose-out` writes a proposed table. Review it as a PR diff.
Do not push from the resolver.

## Collectors

Linux and Windows PCI collectors exist now. The Apple collector
reads fixture output in CI and, on macOS, sysctl / system_profiler /
ioreg. Android and device-tree collectors parse fixture output.

```bash
anychip ids collect --platform linux --fixtures tests/fixtures/ids/collect-linux.json
anychip ids collect --platform windows --fixtures tests/fixtures/ids/collect-windows.json
anychip ids collect --platform apple --fixtures tests/fixtures/ids/collect-apple.json
anychip ids collect --platform android --fixtures tests/fixtures/ids/collect-android.json
anychip ids collect --platform device-tree --fixtures tests/fixtures/ids/collect-dt.json
```
