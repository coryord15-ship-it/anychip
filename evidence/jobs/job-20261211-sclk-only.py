import re, collections
slog = open("/home/user/tools/hipblaslt-kernel-pick/ab-sampler-20261211.log", errors="replace").read()
sclk, mclk, pwr = [], [], []
for b in slog.split("=== "):
    m = re.search(r"sclk clock level: \S+ \((\d+)Mhz\)", b)
    if m: sclk.append(int(m.group(1)))
    m = re.search(r"mclk clock level: \d+ \((\d+)Mhz\)", b)
    if m: mclk.append(int(m.group(1)))
    m = re.search(r"Average Graphics Package Power \(W\): ([0-9.]+)", b)
    if m: pwr.append(float(m.group(1)))
def summ(n, xs):
    if not xs: print(n, "none parsed"); return
    s = sorted(xs); print(f"{n}: n={len(s)} min={s[0]} median={s[len(s)//2]} p90={s[int(len(s)*0.9)]} max={s[-1]}")
summ("SCLK", sclk); summ("MCLK", mclk); summ("POWER", pwr)
print("SCLK top:", collections.Counter(sclk).most_common(4))
print("DONE_SCLK", flush=True)
