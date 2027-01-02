SRC = "~/joe-link/joe-link-linux.py"
src = open(SRC).read()
i = src.find("tabOptPower")
seg = src[i - 300:i + 300]
print("TABBAR_REGION backslash_count:", seg.count(chr(92)), "newline_count:", seg.count(chr(10)))
j = src.find("pageOptPower")
seg2 = src[j - 200:j + 200]
print("PAGEDIV_REGION backslash_count:", seg2.count(chr(92)), "newline_count:", seg2.count(chr(10)))
# exact separator between the power page div close and the following content
k = src.find('id="opt-power"')
seg3 = src[k:k + 120]
print("AFTER_POWER_DIV charcodes:", [ord(c) for c in seg3[:60]])
print("AFTER_POWER_DIV as list:", list(seg3[:60]))
# JS region separator check
m = src.find("tabOptPower').onclick")
seg4 = src[m:m + 90]
print("AFTER_ONCLICK charcodes:", [ord(c) for c in seg4[:50]])
# does the plain-quote button anchor exist?
a1 = '<button class="tab" id="tabOptPower">POWER PROFILE</button><button class="tab" id="tabJobs">JOBS</button>'
print("PLAIN_BUTTON_ANCHOR_COUNT:", src.count(a1))
a2 = '<div id="pageOptPower" style="display:none"><div id="opt-power">loading\u2026</div></div>'
print("PLAIN_DIV_ANCHOR_COUNT:", src.count(a2))
print("[done] tabsfix-probe4")
