#!/usr/bin/env python3
"""Zero-blocked ledger reclassification (Jan 1, 2027) — applies the
BLOCKED-AUDIT dispositions + Cory's zero-blocked order via build_ledger.py
ONLY. Run from the campaign home. Flips only lines whose CURRENT status is
still BLOCKED or NOT-RUNNABLE (WHY session 2 may have moved some first);
everything else is reported as skipped. #1766 stays NOT-RUNNABLE (Cory's
MIGraphX settlement — a decision, not a block)."""
import re, sys
sys.path.insert(0, '.')
from build_ledger import update_status, BASE
LEDGER = f'{BASE}/LEDGER.md'

Q = 'QUEUED'
FLIPS = {}
def add(ids, line):
    for i in ids: FLIPS[i] = line

# (a) five no-reason SERVE legs — routes per BLOCKED-AUDIT §2.1
add([1636], f"{Q} | run path: preempt/resume leg in the session-9 miniature engine (zero-blocked: vehicle exists; leg never run, now scheduled)")
add([1655], f"{Q} | run path: mixed code+prose capture via the fp8cap pipeline (session-7 vehicle; leg never run, now scheduled)")
add([1670], f"{Q} | run path: client-side timing leg on the miniature-engine server (leg never run, now scheduled)")
add([1673], f"{Q} | run path: scheduler simulation rerun with mixed decode lengths (leg never run, now scheduled)")
add([1678], f"{Q} | run path: special-token prompt leg on the miniature engine (leg never run, now scheduled)")
# (b) stale premise
add([268], f"{Q} | premise dead (audit §2.2): ROCm headers present and in routine use since session 7; direct-library harness compilable")
# (d) conv via emulation
add([1713, 1714, 1789, 1790], f"{Q} | run path: emulation via im2col over native FP8 GEMM lanes; MIOpen native-FP8 absence stands as a census fact, not a block")
# C1 Vulkan cluster (26)
add([270, 354, 447, 546, 547, 655, 708, 956, 1018, 1108, 1345, 1374, 1487, 1621, 1661, 1700, 1701, 1709, 1754, 1755, 1767, 1791, 1792, 1793, 1860, 1916],
    f"{Q} | run path: zero-blocked build C1 (custom Vulkan FP8 shader harness, zero-blocked/c1_vulkan/)")
# C2 fake-quant cluster (28)
add([238, 260, 1351, 1367, 1415, 1424, 1425, 1438, 1440, 1453, 1454, 1468, 1469, 1478, 1479, 1480, 1483, 1606, 1607, 1608, 1628, 1639, 1649, 1650, 1651, 1662, 1679, 1688],
    f"{Q} | run path: zero-blocked build C2 (fake-quant FP8 inference harness, zero-blocked/c2_fakequant/)")
# C3 / C4 / C5
add([1573, 1591, 1592], f"{Q} | run path: zero-blocked build C3 (LoRA fine-tune vehicle incl. block-streaming OffloadTrainer, zero-blocked/c3_finetune/)")
add([1107, 1117, 1133, 1134, 1160, 1298, 1341], f"{Q} | run path: zero-blocked build C4 (vehicle models: enc-dec / multimodal / MLA / split, zero-blocked/c4_vehicles/)")
add([1604], f"{Q} | run path: zero-blocked build C5 (mixed-precision batch in the miniature engine, zero-blocked/c5_mixedbatch/)")
# C6 installs (11)
add([1580, 1704, 1705, 1746, 1756, 1757, 1795, 1796, 1797, 1861, 1917],
    f"{Q} | run path: zero-blocked build C6 (staged gated installs, zero-blocked/c6_installs/; --go on Cory's download okay)")
# C7 iGPU (3)
add([1875, 1876, 1939], f"{Q} | run path: zero-blocked build C7 (iGPU via alternate lanes: Vulkan FP16 + raw-HIP, zero-blocked/c7_igpu/)")
# C8 (1)
add([1708], f"{Q} | run path: zero-blocked build C8 (FP8 GGUF type: design + reference done, zero-blocked/c8_fp8gguf/; integration sized 2-4 days, queued)")
# 5700 EMUL (22) + 5700 MULTI (6) + second-GPU MULTI (46) — Cory's Jan 1 order lifts the scope-out
add([1877, 1878, 1879, 1882, 1890, 1891, 1892, 1895, 1900, 1902, 1903, 1904, 1905, 1907, 1909, 1910, 1911, 1918, 1921, 1924, 1932, 1940,
     1943, 1945, 1948, 1961, 1968, 1979,
     1941, 1942, 1946, 1947, 1949, 1950, 1951, 1952, 1953, 1954, 1955, 1958, 1959, 1960, 1963, 1964, 1965, 1966, 1967, 1969, 1970, 1971, 1972, 1973, 1974, 1975, 1977, 1980, 1981, 1982, 1984, 1985, 1986, 1987, 1988, 1989, 1990, 1992, 1993, 1994, 1995, 1996, 1997, 1998, 1999, 2000],
    f"{Q} | run path: 5700 XT via Cory's emulated paths (fix state verified first); second device = the 5700 as second GPU; Cory's Jan 1 zero-blocked order lifts the Dec 31 scope-out for this population")
# power/profile/clock (12)
add([667, 668, 669, 683, 699, 700, 701, 716, 717, 726, 1798, 1827],
    f"{Q} | runs when Cory is home; his Jan 1 zero-blocked order counted as the go, flagged for his veto")
# windows boot (2)
add([1706, 1707], f"{Q} | scheduled for the next Windows boot (no reboot without Cory)")
# wall-as-result: second identical GPU / second machine / tensor-parallel
add([1862], f"{Q} | run every leg the box supports; the second-identical-GPU comparison closes with the wall as the RESULT (hardware absent is a finding, not a block)")
add([1991], f"{Q} | run every leg the box supports; the second-machine comparison closes with the wall as the RESULT (hardware absent is a finding, not a block)")
add([1185], f"{Q} | run every leg the box supports; the tensor-parallel leg closes with the wall as the RESULT (single-GPU box is a finding, not a block)")
# access-step queued
add([1931], f"{Q} | behind its access step: runs when Cory is at the box in a live desktop session (named step, not a block)")
add([1663], f"{Q} | behind its access step: a Cory-driven Unsloth Studio session or a job-accessible Studio API (named step, not a block)")
# NOT-RUNNABLE technical population (22 of 24; #1766 excluded by design)
add([556, 557], f"{Q} | run path: loop-grouped FP8 calls; the absence of a grouped/mixed-shape call is the finding (wall-as-result for the native half)")
add([606], f"{Q} | run path: two-process cross-build comparison; the one-process coexistence half closes wall-as-result")
add([650, 658, 661, 662, 677, 720, 721, 727, 1813, 1818],
    f"{Q} | run path: in-job analogues (process restart, idle-gap curves, day anchors); the reboot/suspend/system-transition half closes wall-as-result")
add([670, 671, 706], f"{Q} | run path: checkpointed chunked runs across sessions (the 7200 s agent cap is a scheduling fact, not a block)")
add([678, 679, 719], f"{Q} | closes with the wall as the RESULT: physical airflow/ambient manipulation has no in-job leg (the wall is the finding)")
add([702, 728], f"{Q} | run path: coarse rocm-smi power-trace leg runs; the fast-trace half closes wall-as-result (instrument absent; an external meter is a purchase, Cory's call)")
add([730], f"{Q} | run path: a later day now exists; runs as a two-day anchor leg")
add([1671], f"{Q} | run path: proxy rating legs in the harness (cf. #1614); the human-rating leg runs with Cory as the rater")

def current_status(n):
    lines = open(LEDGER).read().splitlines()
    parts = lines[n - 1].split(' | ')
    return parts[2].split()[0] if len(parts) >= 3 else 'UNKNOWN'

done, skipped = [], []
for n in sorted(FLIPS):
    st = current_status(n)
    if st in ('BLOCKED', 'NOT-RUNNABLE'):
        update_status(n, FLIPS[n])
        done.append(n)
    else:
        skipped.append((n, st))
print(f"flipped: {len(done)}")
print(f"skipped (already moved): {skipped}")
