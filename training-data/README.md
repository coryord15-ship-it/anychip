# training-data

These files are inert reference material from archived experiment scripts.
They are never imported, executed, or collected as tests.

The engine, the workflows, and the test suite must not import or run
anything under this folder. `tests/test_training_data.py` checks that no
module outside this folder imports from `training-data`.

Encoded shader payloads and chat-role marker lines live in `payloads/`.
That folder is labelled data. The PR guard still scans it for instructions
aimed at an agent.

Binary blobs that arrived with the archive were removed. See
`harness_pack/files/vulkan/batchA/REMOVED-BINARIES.md`.

`muse-export/` is the second reference batch. It follows the same rule:
inert files, never imported or executed. It adds 96 files.

`remaining/joe-link/` was removed. It was remote-access tooling, not benchmark code.
The stored tree now has 4095 files.
