## Data submission

This pull request adds or updates measurement data under
`chips/<vendor>/<chip-id>/`.

### Checklist

- [ ] Branch name is `data/<chip-id>/<topic>`
- [ ] This PR touches only `chips/<vendor>/<chip-id>/` plus generated indexes (`findings-ledger.json`, `FINDINGS-LEDGER.md`)
- [ ] One topic only
- [ ] Records include: sclk stamp from the device sensor, device attribution (PCI/hwmon), config, measurement_class, tops_v1 counting_basis, source commit/log, settings_id
- [ ] Folder name matches the IDs inside the records
- [ ] No existing measured value was edited; superseded values have a pointer
- [ ] AI-driver disclosure line is present
- [ ] `anychip validate chips/<vendor>/<chip-id>` (or `anychip post --dry-run`) passed locally
- [ ] CI `data-validate` is expected to run
- [ ] Nothing was posted upstream
- [ ] I did not push to `main`
