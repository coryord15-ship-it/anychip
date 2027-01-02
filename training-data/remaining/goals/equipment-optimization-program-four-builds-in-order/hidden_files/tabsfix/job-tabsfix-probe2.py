SRC = "~/joe-link/joe-link-linux.py"
lines = open(SRC).read().splitlines()
print("TOTAL_LINES", len(lines))
for i in range(1240, 1300):
    if i < len(lines):
        print(f"{i+1}: {lines[i]}")
print("=== unknown opt tab context ===")
for i, l in enumerate(lines):
    if "unknown opt tab" in l:
        for j in range(max(0, i - 6), min(len(lines), i + 3)):
            print(f"{j+1}: {lines[j]}")
print("[done] tabsfix-probe2")
