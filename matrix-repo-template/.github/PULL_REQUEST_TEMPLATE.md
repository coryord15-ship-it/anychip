## Submission

- [ ] This pull request adds **JSON data only** under `submissions/`.
- [ ] Each bundle is `anychip.submission.v1`, signed with Ed25519.
- [ ] Samples carry `serial_hash` only. Raw serials, hostnames, and usernames are absent.
- [ ] I ran `anychip export --sign` (or equivalent) and `anychip verify` locally.
- [ ] Fixture files, if any, are labelled **FIXTURE DATA**.

Outliers versus other samples of the same SKU are flagged for human review. They are not auto-rejected.

Do not attach executable code. Do not use `pull_request_target`. Do not request self-hosted runners.
