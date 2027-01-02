import os, time

# Read-only CPU snapshot: overall % over a 2s window + top processes by CPU in that window.
def proc_stat():
    with open('/proc/stat') as f:
        parts = f.readline().split()[1:]
    vals = list(map(int, parts))
    idle = vals[3] + vals[4]
    total = sum(vals)
    return total, idle

def pid_times():
    out = {}
    for pid in os.listdir('/proc'):
        if not pid.isdigit():
            continue
        try:
            with open(f'/proc/{pid}/stat', 'rb') as f:
                data = f.read().decode(errors='replace')
            rparen = data.rfind(')')
            comm = data[data.find('(')+1:rparen]
            fields = data[rparen+2:].split()
            utime, stime = int(fields[11]), int(fields[12])
            with open(f'/proc/{pid}/cmdline', 'rb') as f:
                cmd = f.read().replace(b'\0', b' ').decode(errors='replace').strip()
            out[int(pid)] = (utime + stime, comm, cmd)
        except Exception:
            pass
    return out

clk = os.sysconf('SC_CLK_TCK')
load = open('/proc/loadavg').read().split()[:3]
up = float(open('/proc/uptime').read().split()[0])

t0_total, t0_idle = proc_stat()
p0 = pid_times()
time.sleep(2)
t1_total, t1_idle = proc_stat()
p1 = pid_times()

dtotal = t1_total - t0_total
didle = t1_idle - t0_idle
busy_pct = 100.0 * (dtotal - didle) / dtotal if dtotal else 0.0
ncpu = os.cpu_count()

rows = []
for pid, (ticks, comm, cmd) in p1.items():
    if pid in p0:
        d = ticks - p0[pid][0]
        if d > 0:
            pct = 100.0 * (d / clk) / 2.0  # % of one core over the 2s window
            rows.append((pct, pid, comm, cmd))
rows.sort(reverse=True)

print(f"LOADAVG: {' '.join(load)}  (cores: {ncpu}, uptime {int(up//3600)}h{int(up%3600//60)}m)")
print(f"OVERALL CPU BUSY: {busy_pct:.1f}% of all cores")
print("TOP PROCESSES BY CPU (percent of one core; 100% = one full core):")
for pct, pid, comm, cmd in rows[:12]:
    label = (cmd[:110] if cmd else comm)
    print(f"  {pct:6.1f}%  pid {pid:<7} {label}")
