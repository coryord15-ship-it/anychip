# PR guard

`python -m pr_guard` scans a pull request as data. It does not execute the changed files.

## training-data/

`training-data/` is archived reference material. It is never imported or run by the engine.

Under `training-data/`, the guard still runs:

- hidden text, bidi, zero-width, and prompt-injection checks
- the secret scan
- the home-path scan

The guard skips only the code-pattern checks (`eval`/`exec`, `shell=True`, pickle load, and network imports). The archived scripts legitimately use those patterns.

The folder is also limited to text, code, and ledger file types. The binaries allowed are the `.spv` files and the two `.bin` blobs that were already in the archive. A file with the executable bit fails the guard.

A pull request that changes `training-data/` and any path outside it is flagged for owner review.

No file outside `training-data/` may import, exec, read as code, or subprocess-run a path under `training-data/`. `tests/test_training_data.py` checks the package, the tests, and the workflows.
