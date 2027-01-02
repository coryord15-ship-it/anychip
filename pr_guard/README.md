# PR guard

`python -m pr_guard` scans a pull request as data. It does not execute the changed files.

## training-data/

`training-data/` is archived reference material. It is never imported or run by the engine.

Under `training-data/`, the guard still runs:

- hidden text, bidi, zero-width, and prompt-injection checks
- the secret scan
- the home-path scan

The guard skips only the code-pattern checks (`eval`/`exec`, `shell=True`, pickle load, and network imports). The archived scripts legitimately use those patterns.

The folder is limited to text, code, and ledger file types. Binaries are rejected, including `.bin` and `.spv`. A file with the executable bit fails the guard.

`training-data/payloads/` holds encoded shader data and chat-role marker lines moved out of the scripts. In that folder the guard skips only the long-base64 check. It still scans the payload text, and the decoded blob, for instructions aimed at an agent. Secret and home-path scans stay on.

A pull request that changes `training-data/` and any path outside it is flagged for owner review.

No file outside `training-data/` may import, exec, read as code, or subprocess-run a path under `training-data/`. `tests/test_training_data.py` checks the package, the tests, and the workflows.
