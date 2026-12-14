import re, statistics
slog = open("/home/user/tools/hipblaslt-kernel-pick/ab-sampler-20261211.log", errors="replace").read()
blocks = slog.split("=== ")
sclk, mclk, pwr, tmp = [], [], [], []
for b in blocks:
    m = re.search(r"sclk clock level: \S+ \((\d+)Mhz\)", b)
    if m: sclk.append(int(m.group(1)))
    m = re.search(r"mclk clock level: \d+ \((\d+)Mhz\)", b)
    if m: mclk.append(int(m.group(1)))
    m = re.search(r"Average Graphics Package Power \(W\): ([0-9.]+)", b)
    if m: pwr.append(float(m.group(1)))
    m = re.search(r"Temperature \(Sensor edge\) \(C\): ([0-9.]+)", b)
    if m: tmp.append(float(m.group(1)))
def summ(name, xs, unit):
    if not xs: print(f"{name}: none parsed"); return
    xs2 = sorted(xs)
    print(f"{name}: n={len(xs)} min={xs2[0]} median={xs2[len(xs2)//2]} max={xs2[-1]} {unit}")
summ("SCLK", sclk, "MHz"); summ("MCLK", mclk, "MHz"); summ("POWER", pwr, "W"); summ("TEMP", tmp, "C")
import collections
print("SCLK histogram (top):", collections.Counter(sclk).most_common(5))
print("DONE_SAMPLER_PARSE", flush=True)
