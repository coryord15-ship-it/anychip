# training-data payloads

This folder holds encoded shader payloads and chat-role marker lines
that were embedded in the archived scripts. The files are inert data.
They are never imported or executed.

The PR guard skips only the long-base64 check in this folder. It still
scans every payload, including decoded blobs, for instructions aimed at
an agent, and it still runs the secret and home-path scans.
