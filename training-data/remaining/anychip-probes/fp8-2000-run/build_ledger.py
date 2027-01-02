#!/usr/bin/env python3
"""Build LEDGER.md (exactly 2000 lines) for the FP8 2000-ideas campaign.
Also exposes update_status() for later sessions: rewrites one line's status
while preserving the 2000-line invariant."""
import json, re, sys

BASE = '~/workspace/anychip-probes/fp8-2000-run'
IDEAS = json.load(open(f'{BASE}/ideas.json'))

ANSWERED = {
    111: "ANSWERED | settled by FP8 Hammer F4 (fp8-hammer/f4-scale-modes-results.md): per-tensor = per-row = block-32 = block-128 GEMM error, identical to 3 decimals; plus wave-4 #4 (wave4-4-results.md) activation error scale-scope-independent",
    551: "ANSWERED | settled by FP8 Hammer F8 (fp8-hammer/f8-wave5-flavors-results.md): no FP8 batch cliff exists on the tested panel - pick constant to B=200,000",
    560: "ANSWERED | settled by FP8 Hammer F8 (workspace flips 0/64 in FP8) against wave-2 #37's BF16/FP32 flip family (wave2-verification.md): the FP8 flip family is empty on the tested panel",
    861: "ANSWERED | settled by FP8 Hammer F7 (fp8-hammer/f7-hostile-inputs-results.md): denormal-heavy and hostile fills in FP8 - no hangs/stalls, worst rel-L2 1.6e-4, denormals exact",
}
POWER_BLOCKED = [667, 668, 683, 716, 726, 1798]
POWER_REASON = "BLOCKED | needs a power-cap/profile change - Cory's standing rule: power tests only when he is home with his explicit go"
S5700_EMUL = [1877, 1878, 1879, 1882, 1890, 1891, 1892, 1895, 1900, 1902, 1903,
              1904, 1905, 1907, 1909, 1910, 1911, 1918, 1921, 1924, 1932, 1940]
S5700_MULTI = [1943, 1945, 1948, 1961, 1968, 1979]
S5700_REASON = "BLOCKED | requires the RX 5700 XT - Cory scoped the 5700 out of FP8 work, Dec 31, 2026"
MULTI_SIM_OK = {1944, 1962, 1956, 1957, 1976, 1978, 1983}  # iGPU-named or pure-error simulation
SECOND_MACHINE = [1991]

def initial_status(n, fam):
    if n in ANSWERED:
        return ANSWERED[n]
    if n in POWER_BLOCKED:
        return POWER_REASON
    if n in S5700_EMUL or n in S5700_MULTI:
        return S5700_REASON
    if n in SECOND_MACHINE:
        return "BLOCKED | requires a second machine / network link - none available"
    if fam == 'MULTI' and n not in MULTI_SIM_OK:
        return "BLOCKED | needs a second discrete GPU - the only other discrete card in the box is the RX 5700 XT, scoped out by Cory Dec 31, 2026"
    return "QUEUED | " + slug(IDEAS[str(n)]['text'])

def slug(text, width=95):
    t = re.sub(r'\s+', ' ', text).strip()
    return t[:width]

def line_for(n):
    v = IDEAS[str(n)]
    return f"{n:04d} | {v['family']} | {initial_status(n, v['family'])}"

def build():
    lines = [line_for(n) for n in range(1, 2001)]
    assert len(lines) == 2000
    with open(f'{BASE}/LEDGER.md', 'w') as f:
        f.write('\n'.join(lines) + '\n')

STATUS_WORDS = ('QUEUED', 'RUNNING', 'DONE', 'ANSWERED', 'BLOCKED', 'NOT-RUNNABLE')

def update_status(n, status_line):
    """status_line: full text after 'NNNN | FAM | ' e.g. 'DONE | verdict - fp8run-FMT.md#3'"""
    assert status_line.split(' | ')[0].split()[0] in STATUS_WORDS, status_line
    path = f'{BASE}/LEDGER.md'
    lines = open(path).read().splitlines()
    assert len(lines) == 2000, len(lines)
    fam = IDEAS[str(n)]['family']
    lines[n - 1] = f"{n:04d} | {fam} | {status_line}"
    with open(path, 'w') as f:
        f.write('\n'.join(lines) + '\n')

if __name__ == '__main__':
    build()
    print('ledger built')
