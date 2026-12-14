# NVMe Storage Log — tracked series (Cory, Dec 13, 10:04 AM)
Read-only measurement only. No formatting, repartitioning, or filesystem changes, ever.
Each campaign milestone appends a dated line: filesystem, block size, LBA format, artifact fragmentation, free GB — so the series can be read against performance shifts over time.

| date (EST) | milestone | filesystem | block size | LBA format | artifact fragmentation | free GB |
|---|---|---|---|---|---|---|
| Dec 12, ~8:15 PM | campaign staging verified (Drop 0) | ntfs3 rw, /dev/nvme1n1p2, INTEL SSDPEKNW010T8, label PROJECT, 954 GB total | not yet measured | not yet measured | not yet measured | 561 |
| Dec 13, ~1:44 AM | cleanup, 140.88 GB removed (Drop 10) | ntfs3 rw | not yet measured | not yet measured | not yet measured | 203.6 |
| Dec 13, ~7:05 AM | blk_int8el_b16 round complete, Q8_0 deleted (Drop 12) | ntfs3 rw | not yet measured | not yet measured | not yet measured | ~190 (after e4m11 deletion, 8:58 AM reading: 190 GB, 81% used) |
| Dec 13, ~6:30 PM | closing cleanup, campaign complete (Drop 20) | ntfs3 rw | not yet measured | not yet measured | heavies removed | 547 |
