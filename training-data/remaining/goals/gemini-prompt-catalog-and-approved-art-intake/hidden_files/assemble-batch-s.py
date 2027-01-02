import re, pathlib
H = pathlib.Path.home()/"workspace/goals/gemini-prompt-catalog-and-approved-art-intake/hidden_files"
STYLE = "Painterly game concept art of a designed creature character, slightly stylized, visible brushstrokes, expressive, not a photograph, not realistic wildlife art."

def parse_md(p):
    lines = p.read_text().splitlines()
    entries=[]; i=0
    while i < len(lines):
        m = re.match(r"^## (.+?) — card: (\S+)\s*$", lines[i])
        if m:
            name, card = m.group(1), m.group(2)
            # find fenced block
            j = i+1
            while lines[j].strip() != "```": j+=1
            k = j+1; buf=[]
            while lines[k].strip() != "```": buf.append(lines[k]); k+=1
            prompt = "\n".join(buf).strip()
            keeper=None
            for t in range(k+1, min(k+6, len(lines))):
                if lines[t].startswith("Keeper check:"): keeper = lines[t][len("Keeper check:"):].strip()
            entries.append((name, card, prompt, keeper)); i=k
        i+=1
    return entries

a = parse_md(H/"batch-s-drafts-a.md")
b = parse_md(H/"batch-s-drafts-b.md")
c = parse_md(H/"batch-s-drafts-c.md")
print("A:", len(a), [e[0] for e in a])
print("B:", len(b), [e[0] for e in b])
print("C:", len(c), [e[0] for e in c])
entries = a+b+c
assert len(entries)==30, len(entries)
ok=True
for name, card, prompt, keeper in entries:
    w = len(prompt.split())
    starts = prompt.startswith(STYLE); hasban = " No " in prompt; hk = bool(keeper)
    bad = not (120<=w<=220 and starts and hasban and hk)
    if bad: ok=False
    print(f"{w:3d} start={starts} ban={hasban} keeper={hk} {name}{'  <<< FAIL' if bad else ''}")
print("ALL OK" if ok else "FAILURES PRESENT")
if ok:
    header = "# Batch S — races feeder, continued: model cards — work animals, mimics, familiars and companions (Oct 30, 2026)"
    out = ["", header, ""]
    for name, card, prompt, keeper in entries:
        out += [f"## {name} — card: {card}", "", "```", prompt, "```", "", f"Keeper check: {keeper}", ""]
    (H/"batch-s-append.md").write_text("\n".join(out))
    print("wrote batch-s-append.md, entries:", len(entries))
