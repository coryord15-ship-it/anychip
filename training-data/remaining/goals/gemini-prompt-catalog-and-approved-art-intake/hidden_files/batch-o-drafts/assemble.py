import re, pathlib, sys

D = pathlib.Path("~/workspace/goals/gemini-prompt-catalog-and-approved-art-intake/hidden_files/batch-o-drafts")
CAT = pathlib.Path("~/workspace/shadowbringer/art/GEMINI-PROMPT-CATALOG.md")
STYLE = "Painterly game concept art of a designed creature character, slightly stylized, visible brushstrokes, expressive, not a photograph, not realistic wildlife art."

def entries_from(fname):
    t = (D/fname).read_text()
    parts = re.split(r"(?=^## )", t, flags=re.M)
    out = {}
    for p in parts:
        p = p.strip("\n")
        if p.startswith("## "):
            head = p.splitlines()[0].strip()
            out[head] = p.rstrip() + "\n"
    return out

groups = {}
for f in ["group-a.md","group-b.md","group-c.md","group-d.md"]:
    groups.update(entries_from(f))
print(f"draft entries loaded: {len(groups)}")

stonepecker = """## Stonepecker Swarm — card: mob-stonepecker-swarm.md

```
Painterly game concept art of a designed creature character, slightly stylized, visible brushstrokes, expressive, not a photograph, not realistic wildlife art. A stonepecker swarm, a prime working flock of thirty grey cliff birds clinging flat to a vertical cliff face, each bird no longer than a person's hand, the flock a scattered chorus of hammer-taps at no shared tempo, like distant masonry. Each bird is compact and deep-chested with a thick neck, slate-grey over its back and wings with faint darker wing barring, ash-grey on its breast paling toward the belly, a dark slate cap over crown and nape, a pale cheek patch, and a dark line through a dark bead-bright eye. Its beak is short, straight, and deep at the base, ending in a chisel edge, dark horn-grey and paler at the worn tip, its slit nostrils shielded by stiff bristle feathers. Zygodactyl feet, two toes forward and two back, grip the cracks with long curved claws while its stiff tail braces against the stone as a third leg, heads blurring in hammering bursts as pale stone chips jump from the face. No lone bird, no giant specimen, no king bird, no woodpecker at a tree, no hooked beak, no seed-cracker cone beak, no bright plumage, no crest, no bird-person, no harpy, no singing pose, no glowing chips.
```

Keeper check: flock of dozens on the face, never a lone bird / slate over ash plumage, dark cap, pale cheek patch / short straight chisel beak, slit nostrils shielded by bristles / zygodactyl feet and stiff tail braced as a tripod / pale stone chips jumping at each burst, chips never glow
"""
groups["## Stonepecker Swarm — card: mob-stonepecker-swarm.md"] = stonepecker

ORDER = [
 "## Dwarf Forge-Clan Elder Male — card: race-dwarf-forge-clan-elder.md",
 "## Elf Deepwood Elder Female — card: race-elf-deepwood-elder.md",
 "## Elf Deepwood Elder Male — card: race-elf-deepwood-elder.md",
 "## Frostbound Winter Herald Female — card: race-frostbound-winter-herald.md",
 "## Frostbound Winter Herald Male — card: race-frostbound-winter-herald.md",
 "## Harankin Long-Road Scout Female — card: race-harankin-long-road-scout.md",
 "## Harankin Long-Road Scout Male — card: race-harankin-long-road-scout.md",
 "## Tuskari Matriarch Female — card: race-tuskari-matriarch.md",
 "## Lizardfolk Sun-Basker Elder Female — card: race-lizardfolk-sun-basker-elder.md",
 "## Lizardfolk Sun-Basker Elder Male — card: race-lizardfolk-sun-basker-elder.md",
 "## Bat-folk Night-Glider Elder Female — card: race-batfolk-night-glider-elder.md",
 "## Bat-folk Night-Glider Elder Male — card: race-batfolk-night-glider-elder.md",
 "## Lithorn Crystal-Backed Elder Female — card: race-lithorn-crystal-backed-elder.md",
 "## Lithorn Crystal-Backed Elder Male — card: race-lithorn-crystal-backed-elder.md",
 "## Orc Ash-Clan War-Mother Female — card: race-orc-ash-clan-war-mother.md",
 "## Gnome Lantern-Tinker Build Female — card: race-gnome-lantern-tinker-build.md",
 "## Gnome Lantern-Tinker Build Male — card: race-gnome-lantern-tinker-build.md",
 "## Starfolk Dimmed Male — card: race-starfolk-dimmed.md",
 "## Stonefolk Quarry-Scarred Male — card: race-stonefolk-quarry-scarred.md",
 "## Ullari Reef-Swimmer Build Female — card: race-ullari-reef-swimmer.md",
 "## Dovren Deep-Delver Elder Female — card: race-dovren-deep-delver-elder.md",
 "## Dovren Deep-Delver Elder Male — card: race-dovren-deep-delver-elder.md",
 "## Vessik Pale Cave Female — card: race-vessik-pale-cave.md",
 "## Vessik Pale Cave Male — card: race-vessik-pale-cave.md",
 "## Dragonkin First-Contact Envoy Female — card: race-dragonkin-envoy-build.md",
 "## Door Mimic — card: model-door-mimic.md",
 "## Gargoyle Sentry — card: model-gargoyle-sentry.md",
 "## Troll Female — card: mob-troll.md",
 "## Troll Male — card: mob-troll.md",
 "## Stonepecker Swarm — card: mob-stonepecker-swarm.md",
]
assert len(ORDER) == 30, len(ORDER)

cat_text = CAT.read_text()
existing_heads = set(h.strip() for h in re.findall(r"^## .+$", cat_text, flags=re.M))

errors = []
for h in ORDER:
    if h not in groups:
        errors.append(f"MISSING DRAFT: {h}"); continue
    if h in existing_heads:
        errors.append(f"DUPLICATE vs catalog: {h}")
    e = groups[h]
    m = re.search(r"```\n(.*?)```", e, re.S)
    if not m: errors.append(f"NO FENCE: {h}"); continue
    prompt = m.group(1).strip()
    wc = len(prompt.split())
    if not prompt.startswith(STYLE): errors.append(f"STYLE OPEN FAIL: {h}")
    if not (120 <= wc <= 220): errors.append(f"WORDCOUNT {wc}: {h}")
    if "Keeper check:" not in e: errors.append(f"NO KEEPER: {h}")
    print(f"{wc:3d}  {h[3:]}")
if errors:
    print("\nERRORS:"); [print(" ", e) for e in errors]; sys.exit(1)

header = """---
# Batch O — races feeder, continued: race variants (§B), last ruins kinds, first mountain kind (Oct 26, 2026)

Roster order resumed at §B: the sixteen race variant cards, whose
cards landed Oct 25–26 via the daily Model-card job (earlier runs
skipped §B for lack of cards), then the last ruins & dungeons kinds
(Door Mimic, Gargoyle Sentry, Troll) and the first mountains &
highlands kind (Stonepecker Swarm). Sex handling per card: the Dwarf
Forge-Clan Elder, Stonefolk Quarry-Scarred and Starfolk Dimmed are
male singles — their cards card no female (the Starfolk female is
explicitly undesigned, the Stonefolk female is reserved for her own
card, and no female dwarf elder card is written); the Tuskari
Matriarch, Orc Ash-Clan War-Mother, Ullari Reef-Swimmer and
Dragonkin Envoy are female singles (the envoy's male is explicitly
not yet art-directed, and the war-mother's male counterpart is not a
rank on her card); the remaining variants are female + male pairs
per their cards, the Dovren pair differing only in named sex and the
parent's slight size slide; the door mimic and gargoyle sentry are
sexless singles (object-monster and carved construct), the troll is
a pair differing only in named sex plus the card's hip-and-belly
slide, and the stonepecker is a sexless swarm single.

"""

batch = header + "\n".join(groups[h].rstrip() for h in ORDER) + "\n"
(D/"batch-o-assembled.md").write_text(batch)
print("\nAssembled OK -> batch-o-assembled.md, chars:", len(batch))
