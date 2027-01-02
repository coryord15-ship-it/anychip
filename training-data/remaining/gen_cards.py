#!/usr/bin/env python3
"""Generate CARD-STANDARD v2 rewrites for 24 Category A mob cards."""
import os

OUT = os.path.expanduser("~/workspace/shadowbringer/art/bible")

STYLE_ANCHOR = ("**Mature painterly realism — a world with weight, painted not\n"
"photographed: honest proportions, aged surfaces, light doing the beauty\n"
"work. Real enough to believe, game enough to play — and every detail\n"
"pays for its milliseconds. Not cartoon, not glossy, and not a copy of\n"
"anyone's look but our own.**")

CAT_A_POS = "anatomically correct quadruped animal, body horizontal, walking on all four legs, head at the front of the body at animal height, natural animal proportions, paws/hooves on the ground, full creature visible in side profile and three-quarter view, wildlife concept art"
CAT_A_NEG = "humanoid, biped, bipedal, standing upright, anthro, furry character, animal-person, human body, human torso, human arms, human hands, wearing clothes, holding a weapon, mascot, cute cartoon"
STYLE_NEG = "cartoon, mascot, cute, glossy plastic skin, photorealistic portrait, photograph, clean and new, oversaturated"
STYLE_CAPTION = "mature painterly realism, a world with weight, painted not photographed, honest proportions, aged surfaces, light doing the beauty work, real enough to believe, game enough to play, not cartoon, not glossy"

RODENT = ("The rodent detail set — skin pore/scar grain and short-fur strand "
"detail — shared by all four rat cards (ashrat, granary rat, plague rat, "
"tomb rat). Subject-specific marks are placement masks or geometry over "
"that set, never a new painted texture.")
CANID = ("The canid coat detail set — guard-hair strands, undercoat density "
"grain, muzzle and paw skin grain — shared across the wolf cards (timber "
"wolf, mistwolf, rime wolf) and sampled by the dog cards (feral farm dog, "
"barrow hound). Subject-specific marks are masks/geometry over that set, "
"never a new painted texture.")
URSID = ("The bear coat detail set — heavy guard-hair strands, dense "
"undercoat grain, muzzle and paw skin grain — shared across the bear cards "
"(black bear, boulderback bear, mossback bear). Subject-specific growths, "
"moss, and scars are geometry or masks over that set, never a new painted "
"texture.")
SUID = ("The suid hide detail set — coarse hide grain, sparse bristle "
"follicles, snout and ear skin grain — shared across the boar cards "
"(brush boar, dire boar, emberback). Mud, scars, and ridge treatments are "
"zone masks or gradients in that set, never a new painted texture.")
LAGO = ("The lagomorph coat detail set — fine dense fur grain, ear skin "
"grain, paw-fur detail — shared across the rabbit and hare cards (meadow "
"rabbit, burrow buck, snow hare, duskhare). Subject-specific marks are "
"masks over that set, never a new painted texture.")
CAPRID = ("The caprid coat detail set — shaggy coat strands, beard grain, "
"horn keratin/metal grain — shared across the goat cards (crag goat, "
"ironhorn goat). Subject-specific marks are masks over that set, never a "
"new painted texture.")
CERVID = ("The cervid coat detail set — short coat grain, neck mane grain, "
"antler velvet/bone detail — shared across the stag cards (forest stag, "
"moonhart). Subject-specific marks are masks over that set, never a new "
"painted texture.")
MOLE = ("The mole velvet detail set — short velvet fur grain, bare digging-"
"skin grain, star-nose feeler detail — shared across the mole cards "
"(deepmole, leymole). Subject-specific marks are masks over that set, "
"never a new painted texture.")
SWAMP = ("The swamp hide detail set — warty/knobbled hide grain, wet-skin "
"specular grain, belly scale/skin detail — shared by the bog lurker and "
"the mire toad, the swamp pair. Subject-specific growths are geometry "
"over that set, never a new painted texture.")

def ramp3(label, deep, anchor, light, note=""):
    s = f"- {label}: deep `{deep}` *(derived)* → **anchor `{anchor}`** → light `{light}` *(derived)*."
    if note: s += " " + note
    return s

def build(c):
    L = []
    L.append(f"# Mob: {c['name']} [PROVISIONAL — Joe draft, Cory veto]")
    L.append("")
    L.append(f"> Provenance: {c['provenance']}; rewritten to CARD-STANDARD.md v2 "
             f"(full character card, field-row breakdown) Oct 16, 2026. "
             f"All design facts are the original card's; analysis and derived lines are marked.")
    L.append(f"> Role: {c['role']}")
    L.append(f"> Body plan: **A — Quadruped mammal** (MOB-ANATOMY-LOCK).")
    L.append("")
    L.append("## 1. IDENTITY — what makes it them")
    L.append("")
    L.append(f"**Portrait.** {c['portrait']}")
    L.append("")
    L.append(f"**Silhouette read.** {c['silhouette']}")
    L.append("")
    L.append("**Signature features — never-drift list.**")
    for i, s in enumerate(c['never'], 1):
        L.append(f"{i}. {s}")
    L.append("")
    L.append(f"**What it is NOT.** {c['not_text']}")
    L.append("")
    L.append(f"**Anatomy & proportions.** {c['anatomy']}")
    L.append("")
    L.append("**Part-by-part breakdown.**")
    L.append("")
    for part, rows in c['parts']:
        L.append(f"**{part}**")
        for r in rows:
            L.append(f"- {r}")
        L.append("")
    L.append(f"**Presence & behavior.** {c['presence']}")
    L.append("")
    L.append("**Variants.**")
    for v in c['variants']:
        L.append(f"- {v}")
    L.append("")
    L.append(f"**Scale line.** {c['scale']}")
    L.append("")
    L.append("## 2. STYLE")
    L.append("")
    L.append(STYLE_ANCHOR)
    L.append("")
    L.append(f"Where the compass bends for this subject: {c['bend']}")
    L.append("")
    L.append("## 3. SURFACE")
    L.append("")
    L.append(f"**(a) Shared detail.** {c['shared']}")
    L.append("")
    L.append("**(b) Full palette — the ramp as a range.** Anchors are the original "
             "card's locked hexes; range ends are *(derived)* from them.")
    for r in c['ramps']:
        L.append(r)
    L.append("")
    L.append("**(c) Region-by-region variation.**")
    for r in c['regions']:
        L.append(f"- {r}")
    L.append("")
    L.append(f"**(d) Life variation.** {c['life']}")
    L.append("")
    L.append(f"**(e) Shader behavior.** {c['shader']}")
    L.append("")
    L.append("## 4. TEXTURE SPEC")
    L.append("")
    L.append(f"- **Albedo:** composed at cook time from {c['albedo_from']} × the §3 ramp. "
             "No per-individual painted albedo; individuals differ by parameter slide.")
    L.append(f"- **Normal:** {c['normal']}")
    L.append(f"- **Roughness:** {c['rough']}")
    L.append(f"- **SSS / thickness mask:** {c['sss']}")
    L.append(f"- **Emissive mask:** {c['emissive']}")
    L.append("- **ORM:** packed per material law; no baked lighting in albedo, ever.")
    L.append("- **Concept target:** 2048×2048 minimum per view; turnaround views 2048+ on the long edge.")
    L.append(f"- **Engine budget:** {c['budget']}")
    L.append("- **Neural-compression friendly:** color variation stays low-frequency in albedo; "
             "fine grain lives in the detail/normal channel; masks are smooth gradients; the shared "
             "detail set tiles cleanly with no visible seams or unique landmarks per tile.")
    L.append("")
    L.append("## 5. GENERATION")
    L.append("")
    L.append("**Pose spec — Category A (pasted in full from MOB-ANATOMY-LOCK.md):**")
    L.append(f"POSITIVE: `{CAT_A_POS}`")
    L.append(f"NEGATIVE: `{CAT_A_NEG}`")
    L.append("")
    L.append("**Card pose notes:**")
    L.append("- Turnaround set: side profile, front view (head-on, low camera), top/back view, "
             "three-quarter view — same individual, identical proportions, signature marks on the "
             "same side in every view. Full body in frame, nothing cropped; plain neutral "
             "background, even flat lighting, no scenery, no floor props.")
    for d in c['detail_passes']:
        L.append(f"- Detail passes: {d}")
    L.append("- No GEAR pass — bare animal in every pass.")
    L.append("- No rune circle in modeling shots (the rune circle is the in-world spawn language only).")
    L.append("")
    L.append("**POSITIVE prompt (doubles as training caption):**")
    L.append(f"`{c['caption']}, {STYLE_CAPTION}, {CAT_A_POS}`")
    L.append("")
    L.append("**NEGATIVE prompt:**")
    L.append(f"`{CAT_A_NEG}, {STYLE_NEG}`")
    L.append("")
    L.append(f"**Forbidden:** standing upright, biped posture, humanoid features of any kind, "
             f"rearing, leaping, scenery{c['forbidden_extra']}.")
    L.append("")
    if c.get('art'):
        L.append(c['art'])
        L.append("")
    else:
        L.append("## Approved reference art")
        L.append("")
        L.append("None filed for this card yet — first renders under this standard become the reference shelf.")
        L.append("")
    text = "\n".join(L)
    path = os.path.join(OUT, c['file'])
    with open(path, "w") as f:
        f.write(text)
    print(c['file'], text.count("\n") + 1, "lines")

CARDS = []

# ---------------- RATS ----------------
CARDS.append(dict(
 file="mob-ashrat.md", name="Ashrat",
 provenance="original card Oct 2026 (thin format)",
 role="forges, chimneys, burned ground · levels 3–6 · fantasy scavenger (rat family)",
 portrait=("A plump rat the color of a cold hearth pushes out of the ash at shin height, "
 "round-bellied where its granary cousin is merely well-fed, because this one eats coal and "
 "charcoal and stores the forge in its body. The coat is soot-black and dense, and it does not "
 "end cleanly: at the ear edges and along the whisker tips the heat that lives in the animal "
 "shows as a dull ember glow, a banked orange that brightens and dims with its breathing "
 "*(derived)*. The head is low and wide, carried forward of the shoulders, the nose working "
 "constantly over warm ground. The eyes are amber-orange and bright. Behind the body the tail "
 "runs long, naked, and dark, trailing through ash it leaves printed with its own passage "
 "*(derived)*. When it is startled the whole animal puffs a breath of fine ash off its coat "
 "*(derived)*. It smells of charcoal and hot stone *(derived)*. Nothing about it is diseased "
 "and nothing about it is clean — it is a hearth animal, soot from nose to tail-tip, and the "
 "glow at its edges is the forge's own light carried around in fur."),
 silhouette=("Low, long, and plump: a horizontal rat body slung close to the ground, a long naked "
 "tail trailing straight back, and two small ember points — ear edges — that read in a dark forge "
 "before the body does. Against its siblings: the granary rat is grey-brown and dusted with grain, "
 "the tomb rat is sleek black, and the plague rat is broken by wet boil clusters; the ashrat alone "
 "is soot-black with ember edges and a forge plumpness the others never carry."),
 never=[
  "A plump soot-black rat on all fours — an animal, at animal height, always.",
  "Ear edges and whisker tips glow dull ember `#C74A1E` — banked heat, never flame, never a bright fire effect.",
  "It eats coal and charcoal and lives in warm ash — the forge habitat is part of the read, not scenery dressing.",
  "Fur is soot-black, anchor `#2E2A26` — never grey-brown (granary), never sleek black-blue (tomb), never mangy and sore-broken (plague).",
  "No sores, no drool, no disease read of any kind — that is the plague rat's whole identity, and it never crosses over.",
  "Tail long, naked, and fully visible — never furred, never short, never curled away.",
 ],
 not_text=("Not a rat-kin, not a biped, not a person in a rat shape — it is an animal, and it is NOT a "
 "person / has no -kin form. Not a fire elemental and not a demon rat: the ember is dull and "
 "banked, a heat signature, not a power display. Not the plague rat in a forge: no sores, no "
 "drool, no sickness. Not a pet — smiths tolerate it, nobody owns it."),
 anatomy=("A big rat built honestly on rat proportions, plumper than its siblings: back line at "
 "roughly a human's shin height *(derived — the rat family's locked low-slung stance, shared "
 "with the plague rat card)*; body length, nose to rump, roughly a human's knee-to-hip leg "
 "length *(derived)*, the tail adding as much again behind it *(derived)*. Head close-up "
 "layer: wide low skull; amber-orange eyes set high and forward; rounded thin ears whose rims "
 "carry the ember glow and read translucent-hot when backlit *(derived)*; incisors pale and "
 "soot-stained at the edges from charcoal *(derived)*. Rig notes: quadruped, low-slung "
 "variant; spine flexible; tail a multi-segment chain that drags; the ear-rim and whisker-tip "
 "glow is an emissive mask (§3e, §4), not geometry, so it survives every animation."),
 parts=[
  ("Head", [
   "base colour: soot-black fur `#2E2A26`, muzzle nearly bare, skin dark grey under the soot",
   "eyes: amber-orange `#D88A1E`, small, set high on the skull, catchlight only",
   "ears: rounded, thin, nearly bare; the rim carries the dull ember glow",
   "teeth: incisors pale, edges soot-stained from charcoal *(derived)*",
   "whiskers: long, the tips glowing dull ember where the heat lives in it",
   "asymmetry: the RIGHT ear rim glows a fraction brighter than the left *(derived)*",
   "function: a scent-and-heat instrument — the nose reads warm ash for buried coal, the glowing ear rims are the heat the animal cannot hide",
  ]),
  ("Body", [
   "base colour: fur anchor `#2E2A26` (full ramp §3b)",
   "markings: ash dust greying the lower flanks and belly where it beds in warm ash *(derived)*",
   "proportions: long and low, and PLUMP — rounder through the ribs and belly than any sibling rat; shoulders hunched higher than the hips",
   "asymmetry: a pale ash handprint-shaped dust patch on the LEFT flank *(derived)*",
   "function: a coal-store body — the plumpness is fuel and insulation, an animal that carries its winter in its belly",
  ]),
  ("Legs", [
   "base colour: fur shortest here, soot-black darkening to bare dark skin at the feet",
   "proportions: short; forelegs shorter than the folded hind legs",
   "function: low stance for flues, ash pits, and the gaps under forge stone",
  ]),
  ("Feet", [
   "feet: long-toed and splayed, dark toes, ash packed between them *(derived)*",
   "claws: pale horn darkened at the tips, too long for the body, worn uneven on stone",
   "function: grip on hot stone and digging through ash and clinker for coal",
  ]),
  ("Tail", [
   "base colour: dark naked skin, deep `#241F1C` *(derived)* → anchor soot-grey *(derived from the fur anchor)* → paler toward the tip *(derived)*",
   "surface: ringed in fine segments, fully naked, never furred",
   "proportions: near body length again behind the rump, trailing straight back on the ground",
   "asymmetry: one healed nick on the RIGHT side, mid-tail *(derived)*",
   "function: counterweight for the low scramble and a ground-feeler dragging through ash *(derived)*",
  ]),
  ("Ears", [
   "base colour: nearly bare dark skin over the rodent detail set",
   "glow: dull ember `#C74A1E` at the rim only — banked, breathing with the animal *(derived behavior of the locked glow)*",
   "function: the forge's tell — a smith reads a glowing ear rim in a dark flue the way a sailor reads a lamp",
  ]),
 ],
 presence=("Habitat: forges, chimneys, burned ground. It lives in warm ash and eats coal and "
 "charcoal. Smiths tolerate them — an ashrat nest means the flue draws true, and a working "
 "forge keeps its rats the way a barn keeps swallows *(locked behavior, expanded)*. Daily "
 "pattern *(derived)*: beds in the ash while the forge is hot, forages the coal store and the "
 "clinker pile as it cools, and is boldest at the shift-change hours when the floor is empty. "
 "Fight: nips and scatters sparks; a cornered nest smolders as one, and the smoke is a real "
 "hazard in a closed forge — the fight is small bites plus a room filling with smoke, and the "
 "player who corners a nest in a closed forge has made the mistake the mob exists to teach. "
 "Social: nests, not packs — a loose colony sharing a warm flue, none of the plague rat's "
 "swarm discipline *(derived from the locked nest fact)*. Spawn: rune circle, forge variant "
 "(in-world only — never in modeling shots). Sound *(derived)*: claw-click on stone, a dry "
 "snuffling, and the faint tick of cooling bristle-tips after a scatter. Drops: ash-globes "
 "(alchemist fire-starters), singed pelts; smiths' luck charm (flavor)."),
 variants=[
  "**Age — young:** smaller, coat less dense, ember only at the ear rims — the whisker tips have not lit yet *(derived)*.",
  "**Age — old:** the plumpest in the nest, ember brightest, ash dust greying the whole lower body *(derived)*.",
  "**Sex:** no reliable visual read; a slight size slide in the rig only *(derived statement)*.",
  "**Elite:** none named — a forge that needs a harder ashrat scales nest count and smoke, not a named variant *(design statement, derived from the card's scavenger role)*.",
  "**Regional:** this card IS the forge form; the granary, plague, and tomb rats are their own cards, not variants of this one *(cross-card discipline)*.",
  "**Seasonal/state:** the ember glow brightens when the animal has fed on fresh charcoal and dims in cold, dead forges — an emissive state parameter, not a repaint *(derived)*.",
 ],
 scale=("Oversized for a rat: body low-slung at roughly a human's shin height *(derived from the "
 "family's locked stance)*, plump through the body, long naked tail extending well behind."),
 bend=("toward banked heat — the one rat allowed a glow, and the glow stays dull: ember, never "
 "flame. The bend is the subject demanding it, not drift."),
 shared=RODENT + " The ember treatment is an emissive mask at ear rims and whisker tips over that set.",
 ramps=[
  ramp3("Fur", "#211E1B", "#2E2A26", "#3B3630", "Individuals slide soot-deep to ash-worn along this range."),
  "- Ember glow: dim `#8A3010` *(derived)* → **anchor `#C74A1E`** — banked heat only; the bright end never reaches flame yellow.",
  "- Eye: **anchor `#D88A1E`** (amber-orange), constant across the range.",
  "- Tail / bare skin: deep `#241F1C` *(derived)* → soot-grey `#4A423C` *(derived)* → pale `#6A5E54` *(derived)* — thin skin, soot over blood.",
 ],
 regions=[
  "**Back and shoulders:** coat at its thickest and blackest; bristle tips may carry the faintest ember dusting after a scatter *(derived)*.",
  "**Flanks:** ash dust greys the lower flank where the animal beds down.",
  "**Belly:** fur sparse, skin dark, ash-caked — the bedding zone.",
  "**Head and face:** fur thin and short; ear rims bare and glowing; whisker tips lit.",
  "**Legs and feet:** fur shortest; feet bare dark skin, ash packed between the toes *(derived)*.",
  "**Tail:** bare along its whole length, darker at the base, paler toward the tip.",
 ],
 life=("Scars and damage: trap scars and burn scars cross the tail and hindquarters *(derived)*; "
 "the coat near a fresh burn grows back greyer, expressed as a ramp slide in a mask, never a "
 "repaint. Age: size, plumpness, and ember brightness slide per §1 Variants. Sex: no visual "
 "axis. State: fed-on-charcoal brightens the emissive parameter; a cold forge dims the whole "
 "colony toward the deep end of the ramp *(derived)*."),
 shader=("Ember: faint emissive at ear rims and whisker tips ONLY (locked glow), pulsing slowly "
 "with breath *(derived behavior)*; sparks in a scatter are VFX, not shader. Tail, ears: thin-skin "
 "subsurface scattering — hemoglobin show-through under the soot. Fur: matte, no gloss; ash dust "
 "raises roughness on the lower body. Wetness: rain kills the ember to a hiss of steam *(derived)* "
 "and darkens the coat via the wetness response. Must NOT: no flame, no lava cracks, no emissive "
 "anywhere except ear rims and whisker tips, no plastic gloss."),
 albedo_from="the shared rodent detail set",
 normal="shared rodent detail + whisker/ear sculpt; ash-dust zone in the roughness channel",
 rough="zoned — coat high-matte, bare skin mid, ash-dusted zones highest",
 sss="tail, ears (thin parts)",
 emissive="ear rims + whisker tips only (locked ember)",
 budget=("common mob — 1024 set. The ember ear-rims and the plump silhouette must read at 1024; "
 "both are silhouette/emissive features, so they will."),
 detail_passes=["head close-up (ember ear rim, whisker tips, amber eye); flank close-up showing ash dust over soot fur; tail texture patch."],
 caption=("a plump soot-black rat with dull ember glowing at its ear edges and whisker tips, "
 "amber-orange eyes, and a long naked dark tail, fur #2E2A26, ember #C74A1E, eye #D88A1E"),
 forbidden_extra=", flame effects, lava cracks, diseased sores, drool",
))

CARDS.append(dict(
 file="mob-granary-rat.md", name="Granary Rat",
 provenance="original card Oct 2026 (thin format)",
 role="farm country, granaries, cellars · levels 1–2 · prey-scavenger",
 portrait=("A big honest rat — that is the whole design, and the card says it plainly: grey-brown, "
 "grain-dust in its fur, a tail scarred from traps, and NOT diseased, because disease is its sewer "
 "cousin's entire identity and this animal's identity is being the clean original. The head is low "
 "and wide, carried forward, the nose working over grain and floorboards. The eyes are dark, "
 "near-black, bright with ordinary animal wariness. The coat is a working farm coat: grey-brown "
 "over the back, paler at the belly, dusted pale with grain dust along the shoulders where it "
 "pushes through sacks and bins *(derived from the locked grain-dust fact)*. The body runs long "
 "and low on short legs, well-fed but not plump — a granary is a good living. The tail trails "
 "long, naked, pink-grey, and carries its biography openly: trap scars, nicks and pale rings where "
 "the farm has tried to catch it and mostly failed. It smells of grain, dust, and warm wood "
 "*(derived)*. Up close it is exactly what a level 1–2 farm country rat should be: a real animal, "
 "in a real place, that would very much like to leave."),
 silhouette=("Low and long: a horizontal rat body close to the ground, a long naked scarred tail "
 "trailing straight back. Against its siblings: no ember glow (ashrat), no sleek black sheen (tomb "
 "rat), no boil clusters breaking the flank line and no drool (plague rat) — the granary rat is the "
 "plain grey-brown baseline the other three are measured against, and the grain-dust pale dusting "
 "on the shoulders is its quiet tell."),
 never=[
  "A big honest rat on all fours — an animal, at animal height, always.",
  "Grey-brown fur, anchor `#6A625A`, belly `#8A8078` — a farm coat, never soot-black, never sleek tomb-black.",
  "Grain-dust in the fur — a pale dusting, heaviest on the shoulders and back *(locked in substance: 'grain-dust in its fur')*.",
  "Tail scarred from traps — pale rings and nicks on the naked tail are the signature biography.",
  "NOT diseased — no sores, no boils, no drool, no red eyes. Disease is the plague rat's card, never this one's.",
  "Eyes dark `#2A2320` — never red.",
  "Tail long, naked `#9A8A80`, fully visible — never furred, never short, never curled away.",
 ],
 not_text=("Not a rat-kin, not a biped, not a person in a rat shape — it is an animal, and it is NOT a "
 "person / has no -kin form. Not diseased and not undead. Not a pet and not cute — it is a pest "
 "with a job in the ecosystem, and the farm wants it gone. Not the plague rat washed clean: the "
 "granary rat was never sick, and rendering it 'recovering' is drift."),
 anatomy=("A big rat on honest rat proportions: back line at roughly a human's shin height "
 "*(derived — the rat family's locked low-slung stance)*; body length, nose to rump, roughly a "
 "human's knee-to-hip leg length *(derived)*, tail adding as much again *(derived)*. Head "
 "close-up layer: wide low skull, dark eyes set high, rounded thin ears with translucent rims "
 "when backlit *(derived)*, clean yellowed incisors *(derived — an honest rat's teeth, never "
 "the plague rat's fangs)*. Rig notes: quadruped, low-slung variant; flexible spine; tail a "
 "multi-segment chain that drags; trap scars are a scar mask on the tail (§3a)."),
 parts=[
  ("Head", [
   "base colour: grey-brown fur `#6A625A`, muzzle short-furred, nose leather dark pink-grey *(derived)*",
   "eyes: dark `#2A2320`, small, set high on the skull, wary catchlight only",
   "ears: rounded, thin, furred outside, rims translucent when backlit",
   "teeth: clean incisors, honestly yellowed *(derived)* — never fangs",
   "whiskers: long, even, unlit — no glow of any kind",
   "asymmetry: a healed trap nick in the LEFT ear rim *(derived)*",
   "function: a scent instrument tuned to grain, seed, and the smell of a cat arriving",
  ]),
  ("Body", [
   "base colour: fur anchor `#6A625A`, belly anchor `#8A8078` (full ramp §3b)",
   "markings: grain-dust pale dusting heaviest over the shoulders and back; belly paler, fur finer",
   "proportions: long and low, back at shin height, well-fed but not plump — leaner than the ashrat",
   "asymmetry: grain dust sits heavier on the RIGHT shoulder, the side it pushes through sacks *(derived)*",
   "function: a storage body — the granary is its larder and its fortress in one",
  ]),
  ("Legs", [
   "base colour: fur shortest here, grey-brown darkening toward the feet",
   "proportions: short; forelegs shorter than the folded hind legs",
   "function: low stance for bins, sacks, and the gap under the granary door",
  ]),
  ("Feet", [
   "feet: long-toed and splayed, dark toes",
   "claws: pale horn, honestly long, worn on wood and stone",
   "function: grip on floorboards and climbing the sack pile",
  ]),
  ("Tail", [
   "base colour: pink-grey anchor `#9A8A80`, darker at the base, paler toward the tip",
   "surface: ringed in fine segments, fully naked, never furred",
   "proportions: near body length again behind the rump, trailing straight back",
   "markings: trap scars — pale rings and nicks along its length (locked)",
   "asymmetry: the deepest trap ring sits LEFT of midline, a third of the way down *(derived)*",
   "function: counterweight for the low scramble and a ground-feeler in dark bins *(derived)*",
  ]),
 ],
 presence=("Habitat: farm country, granaries, cellars. Behavior (locked): flees at half health "
 "toward the nearest hole; three or more together stop fleeing and turn. Fight: bites and "
 "scatters — the first mob that teaches chasing is a mistake: a solo rat runs, runs well, and "
 "the player who chases it through a cellar learns the room the hard way; a group that turns "
 "teaches the second half of the lesson, that numbers change nerve. Daily pattern *(derived)*: "
 "nights in the grain, days bedded in the walls and under floors; boldest at dusk when the farm "
 "quiets. Social: loose colonies around a food source — no pack discipline, just shared "
 "geography and shared alarm *(derived)*. Spawn: rune circle, farm/cellar variant (in-world "
 "only — never in modeling shots). Sound *(derived)*: claw-click on wood, grain shifting, a "
 "thin alarm squeak that starts the scatter. Drops: rat tails (vendor trash), whiskers; rarely "
 "a grain-pearl (flavor)."),
 variants=[
  "**Age — young:** smaller, coat fuller and cleaner, tail unscarred — the traps haven't taught it yet *(derived)*.",
  "**Age — old:** the biggest in the colony, tail rings deepest, grain dust greying the whole back *(derived)*.",
  "**Sex:** no reliable visual read; slight size slide in the rig only *(derived statement)*.",
  "**Elite:** none — the kind does not produce one; a harder granary encounter is more rats turning together, per the locked group behavior *(design statement)*.",
  "**Regional:** this card IS the farm form; ashrat, plague rat, and tomb rat are their own cards, not variants *(cross-card discipline)*.",
  "**Seasonal/state:** harvest season fattens the whole colony toward the plump end of the frame slide; winter leans it *(derived)*.",
 ],
 scale=("Oversized for a rat: body low-slung at roughly a human's shin height *(derived from the "
 "family's locked stance)*, long scarred tail extending well behind."),
 bend=("barely at all — the honest baseline animal, served plainly. Its one texture note is grain "
 "dust, which is the farm doing the styling."),
 shared=RODENT,
 ramps=[
  ramp3("Fur", "#585149", "#6A625A", "#7C7368"),
  ramp3("Belly", "#7A7268", "#8A8078", "#9C948A", "The pale zone never climbs above the flank midline *(derived)*."),
  "- Eye: **anchor `#2A2320`** (dark brown-black), constant across the range — never red.",
  ramp3("Tail / bare skin", "#857467", "#9A8A80", "#B0A294"),
 ],
 regions=[
  "**Back and shoulders:** coat at working length, grain dust heaviest here.",
  "**Flanks:** clean grey-brown, no marks but the dust fall-off — the absence of sores IS the region note.",
  "**Belly:** palest zone, finer fur, floor-dust darkened *(derived)*.",
  "**Head and face:** fur thin and short; skin shows at the muzzle; ears thin, rims translucent.",
  "**Legs and feet:** fur shortest; lower legs dust-pale from floor grain *(derived)*.",
  "**Tail:** bare its whole length; trap scars read pale against the pink-grey.",
 ],
 life=("Scars and damage: the trap-scarred tail is the card's sanctioned damage; ear nicks and a "
 "healed flank bite are permitted at low weight *(derived)* — nothing diseased, nothing wet. "
 "Age and sex per §1 Variants. State: grain dust is a coverage parameter that builds through a "
 "night in the bins and shakes off in rain *(derived)*."),
 shader=("No emissive anywhere — this card locks no glow. Tail and ears: thin-skin subsurface "
 "scattering, hemoglobin show-through. Fur: matte farm sheen, no gloss; grain dust raises "
 "roughness where it sits. Wetness: cellar damp darkens the lower body via the wetness response. "
 "Must NOT: no glow, no wet sore spec, no plastic gloss."),
 albedo_from="the shared rodent detail set",
 normal="shared rodent detail; tail scar rings in the shared scar mask channel",
 rough="zoned — coat high-matte, tail mid, dusted zones highest",
 sss="tail, ears (thin parts)",
 emissive="none — this card locks no glow",
 budget=("junk mob — 512–1024 set (levels 1–2 prey-scavenger, seen in groups at distance). The "
 "scarred tail and the dusted shoulders must survive at the low end; both are zone features, so they will."),
 detail_passes=["head close-up (dark eye, clean incisors); tail close-up showing trap-scar rings; shoulder patch showing grain dust over grey-brown fur."],
 caption=("a big honest grey-brown rat with grain dust in its fur, a pale belly, dark eyes, and a "
 "long naked pink-grey tail scarred from traps, fur #6A625A, belly #8A8078, tail #9A8A80, eyes #2A2320"),
 forbidden_extra=", diseased sores, boils, drool, red eyes, ember glow",
))

CARDS.append(dict(
 file="mob-tomb-rat.md", name="Tomb Rat",
 provenance="original card Oct 2026 (thin format)",
 role="ruins, crypts, ossuaries · levels 8–10 · swarm-scavenger",
 portrait=("A sleek black rat comes out of the crypt dark like it pays rent there — and in a sense "
 "it does: it lives on what the ruins' owners left behind, and it has been doing it long enough "
 "to be professional about it. The coat is sleek where its cousins are mangy or dusty, black "
 "with a cold sheen, kept groomed by an animal that has survived old places by being careful. "
 "The head is low and narrow, the nose testing air that smells of stone dust and old bone "
 "*(derived)*. The eyes are red — the one rat besides the plague rat allowed them, and here they "
 "read tomb-deep and dry, not infected: no drool, no sores, no wetness anywhere on this animal. "
 "The ears are nicked, both of them worked over by years of narrow escapes *(derived distribution "
 "of the locked nicked ears)*. One front paw is missing a toe — a professional survivor's receipt, "
 "kept. The tail trails long and dark behind it, and the whole animal moves with a crypt "
 "economy: no wasted motion, no sound it doesn't mean *(derived)*."),
 silhouette=("Low, long, and sleek: a black horizontal rat shape with a long dark tail, the outline "
 "clean where the plague rat's is boil-broken. Against its siblings: sleek black and dry with red "
 "eyes separates it from the grey-brown granary rat and the soot-and-ember ashrat at a glance; "
 "against the plague rat — same red eyes, opposite texture: sleek and dry versus mangy and wet. "
 "That dry sleekness in a dark ruin is the tell."),
 never=[
  "A sleek black rat on all fours — an animal, at animal height, always.",
  "Fur sleek black, anchor `#2A2A2E` — groomed and dry, never mangy, never dusty, never soot-matte.",
  "Ears nicked (locked) — damage nicks, plural years of them, never torn off.",
  "One paw missing a toe (locked) — the same paw in every view and every render; a whole-pawed tomb rat is the wrong rat.",
  "Eyes red `#A02020`, dry and bright — and NO drool, NO sores, NO disease read: the red here is tomb, not plague.",
  "Tail long, naked, dark `#7A6A62`, fully visible — never furred, never short.",
 ],
 not_text=("Not a rat-kin, not a biped, not a person in a rat shape — it is an animal, and it is NOT a "
 "person / has no -kin form. Not undead: it is a living scavenger in dead places, and rendering "
 "it ghostly or skeletal is drift. Not diseased — that is the plague rat. Not a pet of the dead "
 "and not a familiar: it keeps no master, it keeps itself."),
 anatomy=("A big rat on honest rat proportions, the sleekest of the four: back line at roughly a "
 "human's shin height *(derived — family locked stance)*; body length nose to rump roughly a "
 "human's knee-to-hip leg length *(derived)*, tail adding as much again *(derived)*. Head "
 "close-up layer: narrow low skull; red eyes set high; nicked rounded ears, rims thin and "
 "translucent when backlit *(derived)*; incisors worn short and even by stone-country gnawing "
 "*(derived)*. The missing toe is on a front paw (locked 'one paw missing a toe'; the front "
 "placement is *(derived)* — veto point for Cory). Rig notes: quadruped, low-slung variant; "
 "the missing toe is geometry, fixed; ear nicks are scar masks; tail a multi-segment chain."),
 parts=[
  ("Head", [
   "base colour: sleek black fur `#2A2A2E`, muzzle short-furred, skin dark grey beneath",
   "eyes: red `#A02020`, small, dry, set high on the skull — catchlight, no glow",
   "ears: rounded, thin, NICKED (locked) — multiple healed nicks along the rims",
   "teeth: incisors worn short and even *(derived)*",
   "whiskers: long, dark, unbroken — a groomed animal's whiskers *(derived)*",
   "asymmetry: the LEFT ear carries one more nick than the right *(derived)*",
   "function: a scent instrument for stone dust, old bone, and the draft that means a way out",
  ]),
  ("Body", [
   "base colour: fur anchor `#2A2A2E` (full ramp §3b), sleek with a cold sheen",
   "markings: none sanctioned — the coat's cleanliness is the marking; tomb dust greys the feet only *(derived)*",
   "proportions: long and low, the leanest of the rat cards, shoulders hunched higher than the hips",
   "asymmetry: a single pale healed scratch across the RIGHT flank, fur parted *(derived)*",
   "function: a professional's frame — nothing carried that slows the run between bolt-holes",
  ]),
  ("Legs", [
   "base colour: fur shortest here, black darkening to bare dark skin at the feet",
   "proportions: short; forelegs shorter than the folded hind legs",
   "function: low stance for crypt gaps, sarcophagus lids, and ossuary shelves",
  ]),
  ("Feet", [
   "feet: long-toed and splayed, dark toes — ONE FRONT PAW MISSING A TOE (locked)",
   "claws: dark horn, worn short on stone *(derived)*",
   "asymmetry: the missing toe — fixed paw, fixed toe, every render (side locked by the first approved render)",
   "function: grip on wet stone and bone; the missing toe is the receipt for a trap or a deadfall survived",
  ]),
  ("Tail", [
   "base colour: dark naked skin, anchor `#7A6A62` (full ramp §3b)",
   "surface: ringed in fine segments, fully naked, never furred",
   "proportions: near body length again behind the rump, trailing straight back",
   "asymmetry: two pale healed rings, LEFT of midline, from old traps *(derived)*",
   "function: counterweight and ground-feeler in absolute dark *(derived)*",
  ]),
 ],
 presence=("Habitat: ruins, crypts, ossuaries. It lives on what the ruins' owners left behind. "
 "Behavior (locked): bold in numbers, gone in singles. Fight: swarm bites; the swarm thins "
 "itself by fleeing as it loses members — the fight is a tide with a nerve attached: press it "
 "and it breaks, member by member, into the walls. Daily pattern *(derived)*: days bedded deep "
 "in the masonry, nights working the crypt floors floor by floor; a tomb rat colony's traffic "
 "keeps the old processional ways swept, which is a thing delvers learn to read. Spawn: rune "
 "circle, ruin/crypt variant (in-world only — never in modeling shots). Sound *(derived)*: "
 "near-silence, claw-tick on stone, a dry chitter only when the swarm commits. Drops: old coins "
 "(rare flavor), tomb dust, rat tails (the fancy kind)."),
 variants=[
  "**Age — young:** smaller, coat less sleek, ears barely nicked, all toes present — it has not earned the card yet *(derived)*.",
  "**Age — old:** the colony's elders: nicks deepest, coat greying at the muzzle *(derived)*.",
  "**Sex:** no reliable visual read; slight size slide only *(derived statement)*.",
  "**Elite:** none named — a harder crypt scales swarm count, per the locked swarm behavior *(design statement)*.",
  "**Regional:** this card IS the ruin form; ashrat, granary rat, and plague rat are their own cards *(cross-card discipline)*.",
  "**Seasonal/state:** none — crypts have no seasons; damp state only, via the wetness response *(derived)*.",
 ],
 scale=("Oversized for a rat: body low-slung at roughly a human's shin height *(derived from the "
 "family's locked stance)*, long dark tail extending well behind."),
 bend=("toward dry darkness — sleek, cold, and quiet. The bend is restraint: this rat's menace is "
 "professional, not gross."),
 shared=RODENT,
 ramps=[
  ramp3("Fur", "#1E1E22", "#2A2A2E", "#38383E"),
  "- Eye: **anchor `#A02020`** (red), constant — dry catchlight only, no emissive.",
  ramp3("Tail / bare skin", "#66564E", "#7A6A62", "#948276"),
 ],
 regions=[
  "**Back and shoulders:** sleekest coat on the animal, cold sheen in the detail channel.",
  "**Flanks:** clean black, one sanctioned healed scratch (see breakdown).",
  "**Belly:** fur sparse, skin dark grey, stone-dust pale where it drags *(derived)*.",
  "**Head and face:** fur thin; nicked ears; muzzle skin dark.",
  "**Legs and feet:** fur shortest; feet dusted pale with tomb dust *(derived)*.",
  "**Tail:** bare, darkest of the rat tails, paler toward the tip.",
 ],
 life=("Scars and damage: ear nicks accumulate with age (parameter count), the missing toe is "
 "fixed geometry, trap rings on the tail are scar masks. Age/sex per §1 Variants. State: tomb "
 "dust is a light coverage parameter on feet and belly only — the animal grooms the rest off, "
 "which is itself a locked-adjacent fact: this rat is SLEEK *(derived)*."),
 shader=("No emissive — red eyes are catchlight and pigment, never glow. Fur: cold sleek sheen "
 "via anisotropy in the detail channel, the sleekest coat of the four rats; still matte, never "
 "plastic. Tail and ears: thin-skin SSS. Wetness: crypt damp darkens belly and feet. Must NOT: "
 "no ghostly translucency, no undead pallor, no wet sore spec."),
 albedo_from="the shared rodent detail set",
 normal="shared rodent detail; ear-nick and tail-ring scars in the shared scar mask channel",
 rough="zoned — coat mid (sleekest of the rats), tail mid, skin mid-high",
 sss="tail, ears (thin parts)",
 emissive="none — this card locks no glow",
 budget="common mob — 1024 set. The sleek black read and the missing toe must survive at 1024; the toe is geometry, so it will.",
 detail_passes=["head close-up (red eye, nicked ears); front paw close-up showing the missing toe; flank patch showing the sleek dry coat."],
 caption=("a sleek black rat with nicked ears, red eyes, one front paw missing a toe, and a long "
 "naked dark tail, a professional survivor of ruins and crypts, fur #2A2A2E, tail #7A6A62, eye #A02020"),
 forbidden_extra=", diseased sores, drool, ghostly translucency, undead features",
))

# ---------------- WOLVES ----------------
CARDS.append(dict(
 file="mob-mistwolf.md", name="Mistwolf",
 provenance="original card Oct 2026 (thin format)",
 role="fog country, haunted moors, the shadow of the fen · levels 7–10 · fantasy pack (wolf family)",
 portrait=("A wolf-shaped weather stands in the fog at the fen's edge — that is the locked read and "
 "the card builds everything on it: grey vapor holding a wolf's outline, long-legged and rangy "
 "the way its timber sibling is rangy, but the outline will not hold still. The coat is not a coat; "
 "it is mist with a wolf's zoning remembered in it, darker along the back, paler under the belly, "
 "and it thins and thickens as the animal breathes *(derived)*. Two pale eyes hang in the head "
 "shape, steady, unblinking longer than eyes should be *(derived)*. The teeth are the only fully "
 "solid thing on the animal — white, real, and honest-sized — and when the jaw opens the whole "
 "head reads more solid for a moment, as if biting is what the mist is FOR *(derived)*. It makes "
 "no pad-sound. The cold comes off it in a slow spill at ground level *(derived)*. The fen wolf "
 "hunts meat; this one hunts warmth — and a player learns that standing still by a campfire, "
 "watching the fog learn their shape, is its own kind of fight."),
 silhouette=("A wolf outline that will not resolve: long legs dissolving at the paws into ground "
 "fog, a rangy horizontal body of vapor, two pale eyes carrying the read at distance. Against its "
 "siblings: the timber wolf is solid grey with a dark saddle and a notched ear; the rime wolf is "
 "solid white-maned with ice in the ruff. The mistwolf alone is translucent weather — if the render "
 "reads as a solid grey wolf, it has failed, whatever else it got right."),
 never=[
  "A wolf-shaped weather — quadruped, body horizontal, head at animal height, in wolf outline always.",
  "The body is grey vapor `#8A97A5` holding a wolf's outline — translucent, never a solid painted coat.",
  "Two pale eyes `#C8D8E8` — the steadiest thing in the fog after the teeth.",
  "Teeth are the ONLY fully solid thing `#EDEAE2` — solid teeth in a vapor head, never vapor teeth.",
  "Solid only at the bite (locked behavior) — the modeling read is vapor; solidity is a fight state, not the base form.",
  "It hunts warmth, not meat (locked) — its attention goes to fires, breath, and living heat.",
  "No saddle marking, no notched ear, no ice ruff — those belong to the timber wolf and the rime wolf and never cross over.",
 ],
 not_text=("Not a wolf-kin, not a biped, not a person in a wolf shape — it is an animal-shaped weather, "
 "and it is NOT a person / has no -kin form. Not a ghost of a specific wolf and not an undead wolf: "
 "it is the fen's hunting weather, never a corpse. Not the timber wolf in fog — the timber wolf is "
 "a solid animal that fog happens to; the mistwolf is fog that hunts. Not a translucent plastic "
 "model: the vapor moves, thins, and re-forms."),
 anatomy=("Wolf proportions remembered by weather *(derived from the locked wolf outline)*: "
 "shoulder at roughly a standing human's hip height *(derived — the timber wolf's locked rangy "
 "scale, shared by the family)*; body long, legs long, the lower legs thinning into ground fog "
 "so the animal reads a fraction taller than its solid siblings *(derived visual effect)*. Head "
 "close-up layer: the head is the least-formed part until it bites — eyes pale and steady, "
 "muzzle suggested, teeth fully solid and honest-sized. Rig notes: quadruped gait set shared "
 "with the timber wolf (trot/gallop); the vapor body is a shader state (density mask over the "
 "canid frame), with a solidity parameter the fight drives — bite frames push solidity to full "
 "at the head and forequarters *(derived rig requirements from the locked phase-bite)*."),
 parts=[
  ("Head", [
   "base colour: grey vapor `#8A97A5`, thinning at the muzzle, never a solid coat color",
   "eyes: pale `#C8D8E8`, two steady points, the steadiest read in the head",
   "teeth: `#EDEAE2`, FULLY SOLID — the only solid thing in the head; canines honest, no exaggeration",
   "ears: vapor triangles, edges dissolving, held upright *(derived)*",
   "asymmetry: the vapor parts a fraction wider over the LEFT eye, so that eye reads first *(derived)*",
   "function: a warmth-sense instrument — the head turns toward heat the way a compass needle turns",
  ]),
  ("Body", [
   "base colour: vapor anchor `#8A97A5` (full ramp §3b), darker along the back, paler under the belly — wolf zoning remembered, not painted",
   "proportions: long rangy wolf body, deep chest, tucked waist — the timber wolf's frame in weather",
   "asymmetry: the vapor tears and re-forms slowest over the RIGHT flank *(derived)*",
   "function: a hunting outline — the mist holds the shape because the shape is what hunts",
  ]),
  ("Legs", [
   "base colour: vapor thinning down the leg, dissolving into ground fog at the paws",
   "proportions: long, digitigrade — the family's endurance legs",
   "function: silent movement; these legs make no pad-sound, which is half the dread",
  ]),
  ("Feet", [
   "paws: the least solid part of the animal at rest, solid only in the bite-lunge *(derived from the locked phase-bite)*",
   "function: they leave no tracks in mud — only a cold spot and flattened mist *(derived)*",
  ]),
  ("Tail", [
   "base colour: vapor, trailing and thinning to nothing at the tip *(derived)*",
   "carriage: low and level, the timber wolf's carriage in weather",
   "function: a rudder of mist — and a tell: the tail is the last part to go solid, so a solid tail means the bite is already over",
  ]),
 ],
 presence=("Habitat: fog country, haunted moors, the shadow of the fen. Behavior (locked): the "
 "timber wolf's wraith sibling — it runs as mist with eyes, solid only at the bite; it hunts "
 "warmth. Fight (locked): phase-bites from fog — it is a rumor until it is teeth. Light and "
 "fire make it solid and honest: carry a torch and it fights fair. The fight, played out "
 "*(derived expansion)*: shapes circle in the fog at the edge of firelight; a player who drops "
 "the torch or lets it die fights rumors; a player who keeps the light fights a wolf. Pack: "
 "it runs in a pack-shape *(derived)* — how many of the shapes in the fog are wolves and how "
 "many are weather is a question the card deliberately never answers cleanly. Spawn: rune "
 "circle, fog variant — the circle condenses before the wolf does (in-world only). Sound "
 "*(derived)*: none of its own; the fen goes quiet around it, and its bite lands in that quiet. "
 "Drops: mist-pelts (they unravel by morning unless a tailor works fast — the rush is the point), "
 "cold fangs."),
 variants=[
  "**Age:** none readable — weather has no yearlings; a smaller shape in the pack is a thinner mistwolf, not a young one *(design statement, derived)*.",
  "**Sex:** no visual axis *(design statement)*.",
  "**Elite:** none named — a deeper fog is a density parameter, not a named variant *(design statement)*.",
  "**Regional:** this card IS the fen/moors form; timber wolf and rime wolf are solid animals on their own cards *(cross-card discipline)*.",
  "**State — solidity:** the one true variant axis: vapor (base) ↔ solid (at the bite, or forced by light and fire) — a shader parameter driven by the fight, never two models *(derived from the locked fight)*.",
 ],
 scale=("Real wolf scale, as the timber wolf *(derived)*: shoulder at roughly a standing human's "
 "hip height — read through fog, it looms a fraction larger than it is, and the card lets it."),
 bend=("past the house default toward the spectral — vapor, translucency, and teeth. The bend is "
 "the whole subject; the honest wolf proportions underneath it are what keep it ours."),
 shared=CANID + " The mistwolf samples the frame and gait, not the coat: its surface is a vapor density treatment over the canid frame (see §3e).",
 ramps=[
  ramp3("Mist body", "#6E7B89", "#8A97A5", "#A8B4C0", "This is a density range, not a pigment range — the dark end is thick fog, the light end is a rumor."),
  "- Eye: **anchor `#C8D8E8`** (pale), constant.",
  "- Teeth: **anchor `#EDEAE2`** (solid bone-white), constant — the one color in the card that never goes translucent.",
 ],
 regions=[
  "**Back:** vapor thickest and darkest along the spine — the remembered saddle line.",
  "**Flanks:** mid-density, tearing and re-forming with movement.",
  "**Belly:** palest, thinnest vapor; ground fog spills off it *(derived)*.",
  "**Head:** thinnest at the muzzle, densest around the eyes and teeth.",
  "**Legs:** density falls down the leg until the paws are weather, not anatomy.",
  "**Tail:** a thinning trail of vapor, never a solid brush.",
 ],
 life=("No scars, no age, no coat wear — weather does not keep receipts *(design statement)*. The "
 "variation axes are density (fog thickness of the habitat), solidity (fight state), and eye "
 "steadiness: a mistwolf that has found warmth holds its outline a fraction better *(derived)*."),
 shader=("Vapor: a density/alpha treatment over the canid frame — fresnel-thick at the silhouette "
 "edges, thin face-on, animated tear and re-form in the detail channel; the shader, not a texture, "
 "does the weather. Solidity parameter: light/fire proximity and bite frames raise density to "
 "opaque at the head and forequarters first. Eyes: pale, faint emissive permitted (locked pale "
 "eyes in fog are the read; the emissive is diegetic, the eyes ARE the light source in the fog) "
 "*(derived ruling — veto point)*. Teeth: ordinary bone PBR, fully opaque, always. Must NOT: no "
 "plastic translucency, no ghostly face in the vapor, no solid grey coat at base state."),
 albedo_from="the canid frame's density treatment (see §3)",
 normal="canid frame normals under the vapor treatment; no coat detail at base state",
 rough="vapor treatment — roughness is a density input here, not a surface finish",
 sss="none at base state; in the solid state, ear rims only, as the timber wolf",
 emissive="eyes, faint, pale `#C8D8E8` only (see §3e)",
 budget="common mob — 1024 set for the underlying frame; the vapor is shader work, and the teeth and eyes must read at 1024.",
 detail_passes=["head close-up (solid teeth in the vapor head, pale eyes); solidity-study pass showing vapor ↔ bite-solid at the head; flank patch showing vapor density zoning."],
 caption=("a wolf-shaped weather of grey vapor holding a wolf's outline, two pale eyes, and teeth "
 "that are the only fully solid thing, mist #8A97A5, eye #C8D8E8, teeth #EDEAE2"),
 forbidden_extra=", solid grey coat, ghost face, undead features, saddle marking, notched ear",
))

CARDS.append(dict(
 file="mob-rime-wolf.md", name="Rime Wolf",
 provenance="original card Oct 2026 (thin format)",
 role="snowfields, frozen forest · levels 11–14 · pack hunter",
 portrait=("The timber wolf's winter court comes over the snowfield in single file: a white-maned "
 "wolf, rangy and long the way its forest sibling is rangy, but built over in white and rime until "
 "the animal reads as weather that decided to hunt. The coat is pale blue-white, and at the neck "
 "it rises into the signature mane — a full white ruff with ice grown into it, rime crystals "
 "standing in the fur like the frost has moved in permanently. Its breath steams in short visible "
 "clouds with every exhale, a metronome the player learns to time *(derived from the locked "
 "steaming breath)*. The eyes are pale blue-grey, forward-set, and they carry the family's "
 "measuring stare over ground that hates you — snowfield, frozen forest, footing that is half "
 "the fight. The ears are upright, thick-furred, whole — no notch: that biography belongs to "
 "the timber wolf, and this wolf's story is written in ice instead. Nothing about it hurries. "
 "On its own ground, in its own season, it has never needed to."),
 silhouette=("Rangy and horizontal like the timber wolf, but the read inverts: a white animal with "
 "an ice-loaded mane breaking the neck outline into a crystalline ruff, breath steaming in pulses. "
 "Against its siblings: solid and white and maned where the mistwolf is vapor; pale, ice-ruffed, "
 "and unscarred where the timber wolf is grey, saddled, and notched. In falling snow the mane's "
 "ice catches what light there is — the rime wolf is the only wolf that glitters, and only there."),
 never=[
  "A white-maned wolf on all fours — quadruped, body horizontal, head at animal height.",
  "Mane anchor `#EDEEF0` — a full white ruff at the neck, with ICE IN THE RUFF (locked): rime crystals in the mane fur, never a clean show-dog mane.",
  "Coat pale `#CBD2D8` — winter white-blue, never the timber wolf's grey saddle zoning.",
  "Eyes pale blue-grey `#8FB4C8` — never amber (timber), never mist-pale glowing (mistwolf).",
  "Breath steaming (locked) — visible in every cold state; a rime wolf not steaming is a failed render.",
  "Ears whole — the notch is the timber wolf's signature and never appears here.",
  "Frost breath in short cold cones (locked fight fact) — a weapon, short-ranged, honestly sized.",
 ],
 not_text=("Not a wolf-kin, not a biped, not a person in a wolf shape — it is an animal, and it is NOT a "
 "person / has no -kin form. Not a dire or monster wolf: no size exaggeration, no ice armor, no "
 "crystal growths anywhere but the rime in the mane fur. Not the mistwolf gone solid: this is a "
 "real animal in real winter. Not tame, not a sled dog, no collar, no wag."),
 anatomy=("The family's honest wolf frame at real wolf scale: shoulder at roughly a standing "
 "human's hip height *(derived — timber wolf locked scale, shared)*; body long, legs long, chest "
 "deep and narrow. The mane adds visual mass at the neck without adding body mass *(derived)*. "
 "Head close-up layer: long narrow muzzle, nose black and wet, rime frosting the whisker bases "
 "*(derived)*; pale blue-grey eyes under a slight brow shelf; ears upright, furred, whole. Teeth: "
 "canines honest, carnassial shear behind *(derived — real dentition)*; the frost breath comes "
 "from the lungs, not the teeth — the mouth in close-up is a wolf's mouth, not a dragon's "
 "*(derived ruling)*. Rig notes: quadruped with the family trot/gallop gait set; the mane is a "
 "length/density zone in the canid set with a rime-crystal mask (§3a); breath steam is VFX on "
 "the exhale cycle; ice footing changes the gait, not the rig *(derived)*."),
 parts=[
  ("Head", [
   "base colour: pale coat `#CBD2D8`, muzzle fur short, nose black and wet, rime frosting the whisker bases *(derived)*",
   "eyes: pale blue-grey `#8FB4C8`, forward-set under a slight brow shelf, catchlight — no glow",
   "teeth: canines long but honest, carnassial shear behind *(derived)*, no exaggeration",
   "ears: upright, thick-furred, WHOLE — no notch, ever",
   "breath: steaming with every exhale (locked) — VFX, timed to the breath cycle *(derived)*",
   "asymmetry: rime builds heavier on the LEFT cheek ruff, the windward side on its home ground *(derived)*",
   "function: a scent-and-measure instrument that also breathes the terrain's cold as a short-range weapon",
  ]),
  ("Body", [
   "base colour: coat anchor `#CBD2D8`, mane anchor `#EDEEF0` at the neck (full ramp §3b)",
   "markings: no saddle — the coat pales evenly; snow loads the back and mane until shaken off *(derived state)*",
   "proportions: long rangy body, deep narrow chest, waist tucked — the endurance frame, winter-built",
   "asymmetry: snow and rime load heavier on the LEFT flank after a storm crossing *(derived)*",
   "function: an endurance frame insulated for ground that hates everything on it",
  ]),
  ("Legs", [
   "base colour: coat paling down the leg toward the mane's white",
   "proportions: long, digitigrade, the family's running legs",
   "function: snow travel — the pack crosses in single file, each wolf spending the leader's broken trail *(derived)*",
  ]),
  ("Feet", [
   "paws: large for the frame, furred between the toes *(derived)*, dark leathery pads",
   "claws: dark, blunt, ice-worn *(derived)*",
   "function: spread and grip on ice and crusted snow — the terrain is half the fight and these feet are its answer",
  ]),
  ("Tail", [
   "base colour: full-length pale fur, top coat-toned, underside mane-white *(derived)*",
   "carriage: low and level — the family carriage; never up, never wagging",
   "function: a rudder at the gallop and a kept-blank signal flag, as the timber wolf's",
  ]),
  ("Mane", [
   "base colour: anchor `#EDEEF0`, the whitest zone on the animal",
   "surface: long ruff fur with rime crystals grown into it (locked) — crystals in the fur, never a crystal structure replacing fur",
   "proportions: full around the neck and cheeks, falling away at the shoulders",
   "asymmetry: crystal load heavier on the LEFT side *(derived)*",
   "function: insulation and display in one — the winter court's collar, and the silhouette break that names the animal",
  ]),
 ],
 presence=("Habitat: snowfields, frozen forest. Behavior (locked): the timber wolf's winter "
 "court — same fear-smelling pack discipline, on ground that hates you: the pack smells fear, "
 "a wounded player's blood is a dinner bell, and it prioritizes low-health targets and calls "
 "kin with howls, exactly as the timber wolf card locks for the family. Fight (locked): pack "
 "bites on ice footing — the terrain is half the fight; frost breath in short cold cones. The "
 "player's footing slips; the wolves' doesn't. The frost breath punishes the turtle: hold a "
 "shield up on ice and the cone goes around it in cold *(derived expansion)*. Daily pattern "
 "*(derived)*: the pack travels at the grey hours, beds in the lee of drifts at midday, and "
 "hunts the snowfield edge at dusk. Spawn: rune circle, snow variant (in-world only). Sound: "
 "pads near-silent on snow, breath steaming in rhythm, the howl — and ice ticking in the mane "
 "when it shakes *(derived)*. Drops: rime pelts (top tailoring), frost fangs."),
 variants=[
  "**Age — yearling:** smaller, mane short, rime sparse — the ice hasn't moved in yet *(derived)*.",
  "**Age — old:** mane fullest and most ice-loaded, muzzle frosting toward mane-white, trot stiff in the first strides *(derived)*.",
  "**Sex:** males slightly larger through neck and chest; females finer in the muzzle — frame slide only *(derived)*.",
  "**Seasonal:** the card's canonical state is full winter (locked habitat). A thaw state exists as a parameter — mane thins, rime melts to wet — and the card never renders summer grey: grey is the timber wolf's whole coat *(derived ruling, cross-card discipline)*.",
  "**Elite:** none named — the pack's eldest is the old-variant slide *(design statement)*.",
  "**Regional:** this card IS the winter form; timber wolf and mistwolf are their own cards *(cross-card discipline)*.",
 ],
 scale=("Real wolf scale, as the timber wolf *(derived)*: shoulder at roughly a standing human's "
 "hip height, body long and low-slung — it looks up at you across the snow, and the snow is on its side."),
 bend=("toward winter at its most beautiful and least kind — ice in the mane, light through rime. "
 "The beauty is the engine's light on a real animal, not ornament glued on."),
 shared=CANID,
 ramps=[
  ramp3("Coat", "#B4BCC4", "#CBD2D8", "#DEE3E8"),
  ramp3("Mane", "#DCDDE0", "#EDEEF0", "#F7F8F9", "The mane is always the lightest zone on the animal."),
  "- Eye: **anchor `#8FB4C8`** (pale blue-grey), constant — eyes do not slide.",
 ],
 regions=[
  "**Mane / neck:** longest fur, whitest zone, rime crystals grown in — the crystal load is a mask, denser at the cheeks.",
  "**Back:** coat at mid-pale; snow loads here in weather (state, §3d).",
  "**Flanks:** even pale, no saddle, no zoning break — the evenness is the region note.",
  "**Belly and inner legs:** palest coat, finer fur.",
  "**Muzzle and face:** fur shortest; rime at the whisker bases; nose black, wet.",
  "**Legs and paws:** coat shortens down; toe fur and pads carry the ice read.",
  "**Tail:** full pale fur, underside mane-white.",
 ],
 life=("Scars and damage: coat-level only — a healed scratch parting the flank fur *(derived)*; "
 "the card sanctions no signature wound (the notch is the timber wolf's device). Age/sex per §1 "
 "Variants. State: rime load builds in still cold and sheds in wind or thaw (a mask parameter); "
 "wet state darkens the lower legs via the wetness response."),
 shader=("Fur: anisotropic sheen, cold rim light on the mane when backlit — the one sanctioned "
 "glitter is light in the rime crystals (specular sparkle in the detail channel, never emissive). "
 "Breath steam: VFX. Eyes: catchlight only, no glow. Nose wet gloss. Ear rims: faint SSS when "
 "backlit. Must NOT: no emissive ice, no crystal armor, no plastic translucency, no blue tint "
 "beyond the locked pale range."),
 albedo_from="the shared canid detail set",
 normal="shared canid detail + mane length sculpt; rime crystals in a detail mask, not geometry",
 rough="zoned — coat high-matte, mane high, nose low (wet), crystal mask sparkle in the specular channel",
 sss="ear rims only",
 emissive="none — this card locks no glow",
 budget="common mob — 1024 set. The mane silhouette and the ice load must read at 1024; the mane is a silhouette feature, so it will.",
 detail_passes=["head close-up (pale eye, whole ear, rime at the whisker bases); mane close-up showing rime crystals in the fur; coat patch showing the even pale zoning."],
 caption=("a white-maned wolf with ice in its ruff, breath steaming, and pale blue-grey eyes, a "
 "pack hunter of snowfields and frozen forest, coat #CBD2D8, mane #EDEEF0, eye #8FB4C8"),
 forbidden_extra=", grey saddle, notched ear, amber eyes, ice armor, crystal growths outside the mane",
))

# ---------------- BEARS ----------------
def bear_shared_extra(s): return s

CARDS.append(dict(
 file="mob-black-bear.md", name="Black Bear",
 provenance="original card Oct 2026 (thin format)",
 role="forest, berry slopes · levels 5–7 · solitary",
 portrait=("A black bear gone brown at the shoulders comes down the berry slope at its own pace, "
 "which is the only pace it has ever used: fat from a good autumn, rolling a little at the walk, "
 "the coat black over most of the animal and browning where the sun and the season have worked "
 "the shoulders. The muzzle is scarred — an old, healed argument written across the face in pale "
 "lines *(locked in substance: 'muzzle scarred')* — and it is carried low and swinging, reading "
 "the ground for berries, grubs, and other people's leavings. The eyes are small, dark, and "
 "honest: this animal is lazy, and its laziness is a kind of contract. It bluffs a stand, and "
 "it backs down if you do. Nothing about it wants your fight. Everything about it can finish "
 "your fight in one swipe if you insist — the mass is real, the claws are real, and the fat is "
 "armor over muscle that does not need to be fast, only final. It smells of berry mash, earth, "
 "and warm fur *(derived)*. At the stream it fishes, and a fishing bear defends the spot, not "
 "the world — the most reasonable landlord in the forest, right up to the cubs. Cubs nearby "
 "change every rule."),
 silhouette=("Big, rolling, and front-heavy: a bulky horizontal mass on short-looking legs, the "
 "head low and swinging at the front, the shoulders a brown-tinged hump against the black body. "
 "Against its siblings: no stone plates along the spine (boulderback) and no moss or stone "
 "shards (mossback) — the black bear is the plain original, and its tells are the brown shoulders "
 "and the scarred muzzle on an otherwise unadorned bear."),
 never=[
  "A black bear on all fours — quadruped, body horizontal, head at animal height.",
  "Fur black, anchor `#2E2A26`, gone BROWN AT THE SHOULDERS (locked) — the brown zone is the shoulders, never the whole coat, never red.",
  "Muzzle scarred (locked) — healed pale lines across the muzzle, never fresh wounds, never gore.",
  "Fat from a good autumn (locked) — the canonical animal is fat; a lean black bear is a seasonal state, not the card.",
  "Muzzle tone `#6A5A48`, claws `#D8CFB8` (locked anchors).",
  "Bluff-first behavior (locked): it stands, it bluffs, it backs down if you do — a black bear that charges on sight is a broken render of the behavior.",
 ],
 not_text=("Not a bear-kin, not a biped, not a person in a bear shape — it is an animal, and it is NOT "
 "a person / has no -kin form. (Its rear-up bluff is a behavioral stand, not a modeling pose — "
 "the generation set stays quadruped.) Not a grizzly: no shoulder hump exaggeration, no dish-faced "
 "menace build. Not a pet, not a cartoon bear, no picnic-basket comedy. Not the boulderback or "
 "mossback: no plates, no moss, no shards — plain bear."),
 anatomy=("Honest black-bear scale, the family's baseline: shoulder at roughly a standing human's "
 "waist-to-hip height *(derived — real black bear proportions under the honest law)*; body "
 "length roughly a human's height laid down *(derived)*; mass carried in the barrel and "
 "shoulders, the rear lighter. Head close-up layer: muzzle long-ish for a bear, scarred across "
 "it, nose dark and wet; eyes small and dark; ears rounded, furred, set wide. Teeth: omnivore "
 "honest — canines real but short of a predator's drama, molars flat behind *(derived)*. Rig "
 "notes: quadruped, bulky set; plantigrade feet; a rear-up bluff pose is required rig work "
 "(behavior), with the modeling set staying quadruped; the shoulder-brown zone and muzzle scars "
 "are masks over the bear detail set (§3a)."),
 parts=[
  ("Head", [
   "base colour: black fur `#2E2A26`, muzzle fur shorter and browner, `#6A5A48` at the muzzle",
   "eyes: small, dark brown *(derived tone within the locked palette)*, deep-set, honest and unhurried",
   "teeth: canines honest, molars flat — a berry-and-grub mouth with a swipe behind it *(derived)*",
   "ears: rounded, furred, set wide on the skull",
   "markings: SCARS across the muzzle (locked) — pale healed lines, several, crossing",
   "asymmetry: the deepest muzzle scar runs LEFT of the nose line *(derived)*",
   "function: a forager's instrument — nose first, everything else negotiable",
  ]),
  ("Body", [
   "base colour: fur anchor `#2E2A26`, shoulders gone brown toward the muzzle tone (locked transition)",
   "markings: the brown shoulder zone feathers into the black, never a hard edge *(derived)*",
   "proportions: bulky barrel, mass forward, fat over muscle — the good-autumn build (locked)",
   "asymmetry: the brown reaches slightly further down the LEFT shoulder *(derived)*",
   "function: a storage body — fat is winter carried on the frame, and armor over everything vital",
  ]),
  ("Legs", [
   "base colour: black fur, shortest at the lower leg",
   "proportions: sturdy, shorter-looking under the barrel's mass",
   "function: slope legs — berry slopes and stream banks, power at a walk, one fast swipe at the end of the front pair",
  ]),
  ("Feet", [
   "feet: plantigrade, broad, dark pads",
   "claws: anchor `#D8CFB8`, pale horn, curved, digging-worn",
   "function: digging grubs, turning logs, and the fishing swipe at the stream",
  ]),
  ("Tail", [
   "base colour: black fur, a short stub — the bear family's tail, barely a sentence *(derived)*",
   "function: nearly none, and the card says so: the black bear's signals are posture and voice, not tail",
  ]),
 ],
 presence=("Habitat: forest, berry slopes. Behavior (locked): lazy and honest — bluffs a stand, "
 "backs down if you do; cubs nearby change every rule. Fight (locked): swipes with knockdown "
 "weight; a fishing bear at a stream defends the spot, not the world. The negotiation, played "
 "out *(derived expansion)*: the stand is a question — the bear rears, huffs, shows you the "
 "size — and a player who backs down gets backed down from, every time; a player who charges "
 "the bluff finds out the swipe was never part of the bluff. With cubs, there is no question "
 "stage. Daily pattern *(derived)*: berry slopes at the cool hours, shade and water at midday, "
 "the stream at the fishing light. Social: solitary; a sow with cubs is the exception that "
 "rewrites the encounter. Spawn: rune circle, forest variant (in-world only). Sound *(derived)*: "
 "huffs and jaw-pops in the bluff, the rolling tread, near-silence at the stream. Drops: bear "
 "hide, claws, bear fat (cooking + alchemy)."),
 variants=[
  "**Age — cub:** small, coat even black, stays near the sow; its presence IS the variant rule (see Presence) *(derived)*.",
  "**Age — old:** muzzle scars deepest, coat browning widest at the shoulders, fat thinner *(derived)*.",
  "**Sex:** boars (male) larger through the shoulders; sows finer in the head — frame slide only *(derived)*.",
  "**Seasonal/state:** the canonical animal is autumn-fat (locked). A spring-lean state exists as a frame/fat parameter — same bear, worse temper, and the card says the temper is the parameter players will actually read *(derived)*.",
  "**Elite:** none named *(design statement, from the card's common solitary role)*.",
  "**Regional:** this card IS the plain forest form; boulderback and mossback are their own cards *(cross-card discipline)*.",
 ],
 scale=("Honest black-bear scale *(derived)*: shoulder at roughly a standing human's waist-to-hip "
 "height, body a human's height laid down — it outweighs you, and the fat does not make it slower "
 "than the one swipe requires."),
 bend=("toward the ordinary and the reasonable — the house style at its plainest, on the forest's "
 "most negotiable landlord. Light through black-brown fur, or nothing."),
 shared=URSID,
 ramps=[
  ramp3("Fur", "#211E1B", "#2E2A26", "#3B3630"),
  ramp3("Muzzle / brown shoulder zone", "#57493A", "#6A5A48", "#7E6C56", "The brown is a zone (shoulders + muzzle), never a whole-coat slide."),
  "- Claw: shaded `#C9BCA2` *(derived)* → **anchor `#D8CFB8`** → worn bright `#E8E1CE` *(derived)*.",
 ],
 regions=[
  "**Shoulders:** the brown zone — sun-and-season brown over the black, feathering at the edges.",
  "**Back and flanks:** blackest coat, longest guard hairs.",
  "**Belly:** black, finer fur, fat-softened line *(derived)*.",
  "**Head and muzzle:** fur shortest; muzzle at its anchor tone; scars pale across it.",
  "**Legs and feet:** black, short; claws pale against dark pads.",
  "**Tail:** black, negligible — listed so its negligibility is locked.",
 ],
 life=("Scars: the muzzle scars are the sanctioned signature; body scars stay under the coat and "
 "out of the read *(derived, cross-card discipline — flank scarring is the dire boar's device)*. "
 "Age/sex/season per §1 Variants. State: berry-season staining at the muzzle and paws is a "
 "temporary roughness/tint state, never a repaint *(derived)*."),
 shader=("Fur: anisotropic sheen — black fur carries a brown rim in backlight, which is where the "
 "shoulder-brown reads best. Nose wet gloss; eyes catchlight only, no emissive (none locked). "
 "Ear rims and muzzle skin: faint SSS when backlit. Wet state: stream-wet lower legs darken via "
 "the wetness response. Must NOT: no glossy show coat, no plastic nose beyond wet, no emissive."),
 albedo_from="the shared bear coat detail set",
 normal="shared bear detail + muzzle scar mask sculpt",
 rough="zoned — coat high-matte with sheen in §3e, nose low (wet), pads mid",
 sss="ear rims, muzzle skin (thin parts)",
 emissive="none — this card locks no glow",
 budget="common mob — 1024 set. The brown shoulders and scarred muzzle must read at 1024; both are zone/mask features, so they will.",
 detail_passes=["head close-up (scarred muzzle, small dark eye); shoulder patch showing black-to-brown transition; paw and claw close-up."],
 caption=("a black bear gone brown at the shoulders, its muzzle scarred, fat from a good autumn, "
 "a lazy honest animal of forest and berry slopes, fur #2E2A26, muzzle #6A5A48, claw #D8CFB8"),
 forbidden_extra=", stone plates, moss growth, grizzly hump, fresh wounds",
))

CARDS.append(dict(
 file="mob-boulderback-bear.md", name="Boulderback Bear",
 provenance="card drafted from Cory's Gemini art, Oct 2026 (28-line format); original card's Gemini-approved set carried below unchanged",
 role="rocky hills, old quarries · levels 8–11 · fantasy solitary (bear family)",
 portrait=("The black bear's stone-eating sibling comes off the quarry face like a piece of the "
 "hill deciding to move: a massive grey-brown bear, bigger through the shoulders than its forest "
 "cousin, with a muzzle dusted white with licked minerals — and along its spine, the signature "
 "grown in layers: stony plates crusted over the back like a roof that grew opinions, plate "
 "overlapping plate from the shoulders to the hips, grey stone over grey-brown fur. It licks "
 "minerals from rock faces, and the plates grow with age, so the old ones are walking geology — "
 "the biggest plates, the most layers, the slowest and surest animal on the hill. Moss grows "
 "between the stones *(locked by the approved art)* — green in the seams, never on the belly "
 "or legs. The head is a bear's head, honest and scarred by rock work *(derived)*, carried low; "
 "the eyes are small and patient. It is not in a hurry and it is not bluffing the way its cousin "
 "bluffs: a boulderback's back is a wall, and it knows exactly which side of it you are on."),
 silhouette=("A bear-shaped roofline: massive horizontal bulk, and along the top a broken, layered "
 "line of stone plates that no fur-only animal has. Against its siblings: plates in overlapping "
 "layers along the whole spine separate it from the mossback (stone SHARDS at the shoulders, moss "
 "matted through the fur) and from the black bear (no growths at all). At distance the read is "
 "*bear, with geology* — and the white mineral dust on the muzzle confirms it at mid-range."),
 never=[
  "A massive grey-brown bear on all fours — quadruped, body horizontal, head at animal height.",
  "Stony plates grow along its spine (locked) — layered, overlapping, crusted plates from shoulders toward hips, growing with age.",
  "Muzzle dusted white with licked minerals `#C8BBA8` (locked) — the dust is ON the muzzle, pale against the fur.",
  "Fur grey-brown `#5A4C3E`, plate `#7A746C` (locked anchors) — stone grey, never metal, never crystal.",
  "Moss grows between the stones (art-locked) — in the plate seams only, never on the belly or legs.",
  "Plate-backed defense (locked fight fact): blades glance off the spine — the plates are armor in the fiction and must read as armor in the render.",
  "The approved art's stone growths stud the shoulders and spine like embedded boulders — the boulderback reads literally (art-locked).",
 ],
 not_text=("Not a bear-kin, not a biped, not a person in a bear shape — it is an animal, and it is NOT "
 "a person / has no -kin form. Not a stone golem and not an elemental: plates GROW on a living "
 "bear — fur, flesh, breath, and temper under the stone. Not the mossback: plates in layers "
 "along the spine here, shards at the shoulders and moss in the fur there. Not armored by anyone: "
 "no straps, no shaping, no smith — the plates are pre-shaped by a bear only in the drops."),
 anatomy=("The family's biggest honest frame *(derived from the locked 'massive')*: shoulder at "
 "roughly a standing human's hip-to-waist height and beyond on old animals *(derived)*; body "
 "length a human's height laid down and more *(derived)*; mass in the barrel and shoulders, "
 "plus the plate load carried along the spine. The plates add height along the back line without "
 "adding leg *(derived)*. Head close-up layer: bear head, muzzle long, dusted white at the nose "
 "and lips with licked minerals; eyes small, dark, patient; ears rounded, half-buried in neck "
 "fur *(derived)*. Teeth: omnivore honest, worn flat-er by mineral grit *(derived)*. Rig notes: "
 "quadruped, bulky set; plates are geometry seated on the spine line and must ride the body's "
 "motion without interpenetrating — seated like the roof they resemble, each plate pinned at "
 "its base *(derived rig requirement)*; a rear-up is NOT this bear's telegraph (that is the "
 "mossback's) — the boulderback turns its side or its front to you *(derived from the locked "
 "plate defense)*."),
 parts=[
  ("Head", [
   "base colour: grey-brown fur `#5A4C3E`, muzzle shorter-furred and paler under the dust",
   "markings: muzzle DUSTED WHITE with licked minerals, anchor `#C8BBA8` — the dust caps the nose and lips",
   "eyes: small, dark, patient *(derived tone)*",
   "teeth: omnivore honest, grit-worn *(derived)*",
   "ears: rounded, furred, half-buried in the neck ruff *(derived)*",
   "asymmetry: the mineral dust caps heavier on the RIGHT side of the muzzle, its favored licking side *(derived)*",
   "function: a mineral instrument — the muzzle reads rock faces for salts the body turns to armor",
  ]),
  ("Body", [
   "base colour: fur anchor `#5A4C3E` (full ramp §3b)",
   "markings: STONE PLATES along the spine (locked) — layered, overlapping plates `#7A746C`, moss `#5A7A3A`-toned *(derived hex from the mossback lock, same moss)* in the seams",
   "proportions: massive barrel, shoulders highest, plate line raising the back silhouette further",
   "asymmetry: the largest single plate sits LEFT of the spine at the shoulders *(derived)*",
   "function: a walking geology sample — the back is quarry, armor, and age record in one",
  ]),
  ("Legs", [
   "base colour: grey-brown fur, shortest and dust-pale at the lower leg *(derived)*",
   "proportions: sturdy columns under the plate load",
   "function: quarry legs — rock faces, scree, and the weight of a stone roof, carried at a bear's patience",
  ]),
  ("Feet", [
   "feet: plantigrade, broad, rock-dusted pads *(derived)*",
   "claws: pale horn *(derived from the family claw anchor `#D8CFB8`)*, stone-worn short",
   "function: grip on rock and digging at lick faces",
  ]),
  ("Tail", [
   "base colour: grey-brown fur, a short stub under the plate line's end *(derived)*",
   "function: negligible, as the family's tails are — posture and voice carry this bear's signals",
  ]),
  ("Stone Plates", [
   "base colour: stone anchor `#7A746C` (full ramp §3b) — grey, layered, sedimentary in read",
   "surface: crusted, cracked at the edges, moss in the seams between plates (art-locked)",
   "proportions: plates grow with age — yearlings show nubs, elders a full overlapping roof (locked growth fact)",
   "asymmetry: no two plates match; the set is a grown thing, densest and largest over the shoulders, LEFT-heaviest *(derived)*",
   "function: armor — blades glance off the spine; the plates are the fight, grown one mineral season at a time",
  ]),
 ],
 presence=("Habitat: rocky hills, old quarries. Behavior (locked): it licks minerals from rock "
 "faces, and stony plates grow along its spine with age; the old ones are walking geology. "
 "Fight (locked): plate-backed — blades glance off the spine; fight it from the front and "
 "sides. Otherwise it is a bear, with a bear's whole argument: swipes, mass, and a short temper "
 "for things behind it — which is the point: the plates teach positioning the way the brush "
 "boar's line teaches telegraphs *(derived expansion)*. Daily pattern *(derived)*: lick faces "
 "at the cool hours, shade in the quarry cuts at midday; an old boulderback's circuit of licks "
 "is a map delvers and miners learn. Social: solitary. Spawn: rune circle, quarry variant "
 "(in-world only — never in modeling shots; the approved art's paw-print rune circle is the "
 "spawn language, not a modeling element). Sound *(derived)*: stone ticking as plates shift, "
 "the scrape of claw on rock, a bear's huff with gravel in it. Drops: boulder plates (armor "
 "crafting — pre-shaped by a bear), mineral salts."),
 variants=[
  "**Age — young:** plates are nubs along the spine, dust light — the geology has barely started *(derived from the locked growth-with-age fact)*.",
  "**Age — old:** the full roof — plates layered deepest, moss oldest in the seams, the slowest and surest animal on the hill *(derived)*.",
  "**Sex:** males larger; plate growth identical — stone does not care *(derived)*.",
  "**Elite:** none named — an old boulderback IS the top of the slide, and the card names no elite above geology *(design statement)*.",
  "**Regional:** this card IS the quarry form; black bear and mossback bear are their own cards *(cross-card discipline)*.",
  "**Seasonal/state:** moss in the seams brightens after rain (wetness state); plates themselves never change color with season *(derived)*.",
 ],
 scale=("Massive for a bear *(locked in substance)*: shoulder at roughly a standing human's "
 "hip-to-waist height *(derived)*, the plate line above that — the hill's own proportions, walking."),
 bend=("toward geology — stone and moss on a living bear, pushed as far as the family goes. The "
 "bear underneath stays honest; the roof is the bend."),
 shared=URSID + " Plates are geometry over the set; moss is a seam mask.",
 ramps=[
  ramp3("Fur", "#4A3E32", "#5A4C3E", "#6C5C4C"),
  ramp3("Stone plate", "#68625A", "#7A746C", "#8E887E"),
  ramp3("Mineral dust", "#B4A78F", "#C8BBA8", "#DCD2BE", "Dust is a muzzle-zone mask, never a coat color."),
 ],
 regions=[
  "**Spine / plate zone:** plates overlap along the whole back line, moss in the seams — the body's roof.",
  "**Shoulders:** plates largest here (art-locked: growths stud the shoulders and spine).",
  "**Flanks:** grey-brown fur below the plate line, no growths below the spine zone — moss never reaches the belly or legs (art-locked).",
  "**Belly:** fur only, paler and finer *(derived)*.",
  "**Head and muzzle:** fur shortest at the muzzle; mineral dust caps the nose and lips.",
  "**Legs and feet:** fur shortening down; lower legs rock-dust pale *(derived)*.",
 ],
 life=("Plates grow with age (§1 Variants) — the card's one true life axis, expressed as geometry "
 "count/size parameters, never a repaint. Scars: rock-work scars on the muzzle and forelegs "
 "*(derived)*; the plates themselves crack and re-crust at the edges with age *(derived)*. Sex "
 "per §1. State: moss seam brightness is a wetness parameter."),
 shader=("Stone plates: matte rock, high roughness, moss greener and glossier in the seams when "
 "wet — wetness response, not two materials. Fur: anisotropic sheen as the family's. Mineral "
 "dust: pale, powdery, high roughness on the muzzle mask. Eyes catchlight only; ear rims faint "
 "SSS. Must NOT: no metal plates, no crystal, no emissive, no moss below the plate zone."),
 albedo_from="the shared bear coat detail set (plates via geometry + stone detail)",
 normal="shared bear detail + plate sculpt; plate cracks in the detail channel",
 rough="zoned — fur high-matte, plate highest (dry rock), moss seams variable with wetness, nose low (wet)",
 sss="ear rims only",
 emissive="none — this card locks no glow",
 budget="common mob — 1024 set (fantasy solitary). The plate roofline is geometry and silhouette, so it reads at any budget; moss seams must survive at 1024.",
 detail_passes=["back close-up of stone plates with moss between them (signature, from the original card); open-mouth roar close-up (detail pass only, per the original card); paw and claw close-up; muzzle close-up showing mineral dust."],
 caption=("a massive grey-brown bear with layered stone plates crusted along its spine like a "
 "roof, moss between the stones, and a muzzle dusted white with licked minerals, fur #5A4C3E, "
 "plate #7A746C, dust #C8BBA8"),
 forbidden_extra=", metal armor, crystal plates, moss on the belly or legs, fitted/strapped plates",
 art=("## Approved reference art (carried from the original card)\n\n"
 "Reference files (in `art/gemini-approved/`):\n"
 "- `boulderback-bear.jpg` — studio render: roaring bear, moss and stone growths across the back and shoulders (sampled fur runs dark brown, accent `#644B2C`).\n"
 "- `boulderback-bear-illustrated.jpg` — illustrated-style variant rearing and roaring in a cavern, paw-print rune circle at its feet.\n\n"
 "New details the art adds:\n"
 "- Stone growths stud the shoulders and spine like embedded boulders — the \"boulderback\" reads literally.\n"
 "- Moss grows between the stones, not on the belly or legs."),
))

CARDS.append(dict(
 file="mob-mossback-bear.md", name="Mossback Bear",
 provenance="card drafted from Cory's Gemini art, Oct 11 2026. Name provisional — Cory's call",
 role="apex wilderness mob — the thing that makes the forest feel dangerous (deep forest, caves)",
 portrait=("An enormous cave bear stands in its own green gloom, and the forest has been growing "
 "on it for years: dark brown fur matted with moss until the back is a landscape, and from the "
 "shoulders, stone shards jutting like natural armor — pauldrons no smith made, each one unique "
 "to this bear. The claws are massive. The maw, when it opens, is a red cavern with a roar in "
 "it that arrives as weather. But the detail that makes players careful is not the size — it is "
 "the patience. This is an old animal: scarred, patient, territorial. The forest's landlord. "
 "It does not bluff like the black bear and it does not calculate like the boar. It owns, and "
 "ownership is not a negotiation. Moss grows where it sleeps, so its den is identifiable by "
 "the green — the card's quiet warning system: learn the green, and you will never be surprised "
 "by the landlord coming home. Everything else in the deep forest gives this animal the path, "
 "and the path, on inspection, is wide."),
 silhouette=("Enormous and mountainous: the biggest horizontal mass in the forest cards, the back "
 "line broken by moss matting and the shoulder line broken by jutting stone shards — natural "
 "pauldrons that widen the front silhouette beyond any other bear's. Against its siblings: "
 "shards at the SHOULDERS and moss THROUGH THE FUR here; layered plates along the whole spine "
 "and moss only in the seams on the boulderback; nothing grown at all on the black bear. The "
 "rear-up roar (behavior) doubles the silhouette's height — the one bear whose telegraph is a "
 "skyline change."),
 never=[
  "An enormous cave bear on all fours — quadruped, body horizontal, head at animal height (the rear-up is a telegraph pose, never the modeling pose).",
  "Dark brown fur `#3E332A` matted with moss `#5A7A3A` (locked) — the moss is IN the fur, a matting, not a coating painted on top.",
  "Stone shards jut from the SHOULDERS like natural armor (locked signature) — pauldrons, unique per bear, never along the whole spine (that is the boulderback's plates).",
  "Massive claws, claw ivory `#D8CFB8` (locked).",
  "Roaring maw, maw red `#8A2A20` (locked) — the mouth's red is tissue, wet and dark, never bright.",
  "Old — scarred, patient, territorial (locked character): the age must read in the animal, not just its size.",
  "Moss grows where it sleeps (locked) — its den is identifiable by the green.",
  "Paw-rune spawn variant (locked signature): the mossback is called through a paw-print rune, per the spawn language.",
 ],
 not_text=("Not a bear-kin, not a biped, not a person in a bear shape — it is an animal, and it is NOT "
 "a person / has no -kin form. Not a nature spirit and not a treant: a bear the forest has grown "
 "on, alive and animal under the moss. Not the boulderback: shards at the shoulders, moss in "
 "the fur — never layered plates. Not a boss in bear fur by default: it is an apex mob, and "
 "its menace is territory, not arena mechanics."),
 anatomy=("Enormous, honestly *(locked)*: the largest bear in the bible — shoulder at roughly a "
 "standing human's chest height *(derived — cave-bear scale under the honest law; veto point)*; "
 "body length well past a human's height laid down *(derived)*; mass everywhere, shoulders "
 "widest with the shard load. Head close-up layer: a cave bear's blunt, heavy head; maw red "
 "inside, teeth massive and worn *(derived)*; eyes small, dark, and old — set deep, with scar "
 "tissue in the brow *(derived from the locked scarred fact)*; ears rounded, moss-flecked "
 "*(derived)*. Rig notes (locked in substance): quadruped, bulky; rear-up animation needed for "
 "the telegraph. The shards are shoulder geometry, unique per individual by parameter scatter "
 "over the bear set, and must not intersect the rear-up's arm swing *(derived rig note)*."),
 parts=[
  ("Head", [
   "base colour: dark brown fur `#3E332A`, muzzle shorter-furred, moss-flecked at the crown *(derived)*",
   "eyes: small, dark, deep-set, old — patience as a facial feature *(derived expression of the locked character)*",
   "teeth: massive, worn, ivory darkened with age *(derived)*",
   "maw: interior red `#8A2A20`, wet, cavernous when roaring (locked)",
   "ears: rounded, furred, moss at the edges *(derived)*",
   "markings: old scars across the muzzle and brow (locked: scarred), pale and healed",
   "asymmetry: the deepest brow scar crosses the LEFT brow *(derived)*",
   "function: the landlord's face — built to roar a telegraph the whole clearing hears",
  ]),
  ("Body", [
   "base colour: fur anchor `#3E332A` (full ramp §3b)",
   "markings: moss `#5A7A3A` MATTED through the fur of the back and flanks — the forest growing on the animal (locked); the moss map is a coverage mask, densest where it sleeps *(derived expression)*",
   "proportions: enormous barrel, shoulders the widest line, mass carried like terrain",
   "asymmetry: moss coverage runs heavier on the RIGHT flank, its favored sleeping side *(derived)*",
   "function: terrain that breathes — the body's job is to make the forest itself feel owned",
  ]),
  ("Legs", [
   "base colour: dark brown fur, moss flecks fading down the leg *(derived)*",
   "proportions: massive columns, front pair heaviest",
   "function: the charge and the swipe — and the rear-up, which puts the whole mass on the hind pair for the telegraph",
  ]),
  ("Feet", [
   "feet: plantigrade, enormous, dark pads",
   "claws: MASSIVE, ivory anchor `#D8CFB8` — the biggest claws in the bear family (locked in substance)",
   "function: digging dens, turning boulders, and the swipe that ends arguments",
  ]),
  ("Tail", [
   "base colour: dark fur, a short stub lost in the moss matting *(derived)*",
   "function: negligible — this bear's signals are the roar and the skyline",
  ]),
  ("Stone Shards", [
   "base colour: stone anchor `#6B6F75` (full ramp §3b) — grey, sharp-edged",
   "placement: the SHOULDERS only (locked signature) — natural pauldrons, never a spine row",
   "proportions: jutting, asymmetric, unique per bear (locked) — parameter scatter, never two bears alike",
   "asymmetry: the largest shard stands on the LEFT shoulder *(derived)*",
   "function: grown armor where the fights arrive — the shoulder is the end that meets the world",
  ]),
 ],
 presence=("Habitat: deep forest, caves. Pack/solo (locked): solo territorial — the anti-pack "
 "apex. Attack telegraph (locked): rears to full height, roars (audio telegraph) — then "
 "charges or swipes. The rear-up is the lesson: a skyline change plus a sound the whole zone "
 "hears, and a window a smart player uses to be somewhere else. Behavior: old, scarred, "
 "patient, territorial — it collects shiny things (locked loot hook: den treasure), and its "
 "den is identifiable by the moss-green where it sleeps (locked). Daily pattern *(derived)*: "
 "long sleeps in the den, slow circuits of the territory at the cool hours; the forest's other "
 "animals time their lives around those circuits. Spawn: paw-rune spawn variant (locked) — "
 "the mossback is called through a paw-print rune circle (in-world only, never in modeling "
 "shots). Sound: the roar first; otherwise near-silence for something its size, which is its "
 "own warning *(derived)*. Loot hook (locked): claws (crafting), pelt (armor), den treasure "
 "(it collects shiny things)."),
 variants=[
  "**Age — young:** none encountered alone in its territory — a young mossback is a rumor from another valley; if rendered, shards are nubs and moss is flecks *(design statement, derived)*.",
  "**Age — old:** the card itself IS the old animal; older still is a size/moss slide, not a new card *(derived)*.",
  "**Sex:** no reliable visual read at this scale; size slide only *(derived statement)*.",
  "**Elite:** the kind produces no named elite — an apex territorial is already the top of its slide *(design statement)*.",
  "**Regional:** this card IS the deep-forest apex; black bear and boulderback bear are their own cards *(cross-card discipline)*.",
  "**Seasonal/state:** moss brightens in the wet season and greys in drought (a moss-state parameter); the bear does not change *(derived)*.",
 ],
 scale=("Enormous *(locked)*: shoulder at roughly a standing human's chest height *(derived)*, "
 "rearing to well over a human's height and a half again *(derived)* — the forest's landlord, "
 "sized like the rumor of itself."),
 bend=("toward the primeval — moss, stone, and age pushed to the family's limit. The bear stays "
 "an animal; the forest on its back is the bend."),
 shared=URSID + " Shards are shoulder geometry; moss is a coverage mask in the fur.",
 ramps=[
  ramp3("Fur", "#2E2620", "#3E332A", "#4E4136"),
  ramp3("Moss", "#48622E", "#5A7A3A", "#6E9248", "Moss is a coverage mask color, living in the fur — never a flat paint layer."),
  ramp3("Stone shards", "#585C61", "#6B6F75", "#80858B"),
  "- Claw: shaded `#C9BCA2` *(derived)* → **anchor `#D8CFB8`** → worn bright `#E8E1CE` *(derived)*.",
  "- Maw: deep `#6E2018` *(derived)* → **anchor `#8A2A20`** → wet highlight `#A03A2C` *(derived)*.",
 ],
 regions=[
  "**Back:** moss matting densest — the sleeping landscape.",
  "**Shoulders:** stone shards jut here and only here; fur between shards moss-flecked.",
  "**Flanks:** moss thinning down the flank, fur reasserting toward the belly.",
  "**Belly:** fur only, darkest, no moss, no shards *(derived boundary)*.",
  "**Head:** fur shortest at the muzzle; scars pale; maw red inside.",
  "**Legs and feet:** moss flecks fade out down the legs; claws pale and massive.",
 ],
 life=("Scars: old and pale across muzzle, brow, and shoulders — a survivor's archive, never "
 "fresh *(derived state of the locked scarred fact)*. Moss coverage grows with age and den "
 "fidelity: a bear that sleeps in one place for years wears that place *(derived mechanism for "
 "the locked moss fact)*. Shard scatter is per-individual parameter, fixed for life once grown "
 "*(derived)*. Season: moss state per §1 Variants."),
 shader=("Moss: soft, light-scattering, brightens and glosses slightly when wet (wetness "
 "response); it must never read as fur dye — the detail channel carries leaf-scale texture. "
 "Fur: anisotropic sheen, dark. Stone shards: matte rock, high roughness. Maw: wet low-roughness "
 "red in the open pose. Eyes: catchlight only. Ear rims: faint SSS. Must NOT: no emissive, no "
 "glowing moss, no polished stone."),
 albedo_from="the shared bear coat detail set (moss via coverage mask)",
 normal="shared bear detail + shard sculpt; moss micro-texture in the detail channel",
 rough="zoned — fur high-matte, moss mid and wet-variable, shards highest, maw low (wet)",
 sss="ear rims only",
 emissive="none — this card locks no glow",
 budget="common mob — 1024 set, apex class: the shard pauldrons and moss matting are silhouette/coverage features and read at 1024. (The card may argue 2048 for a den-boss use; silence in the original means the default stands.)",
 detail_passes=["head close-up (scarred brow, roaring maw — roar is a detail/behavior pass, base stays mouth-closed *(derived ruling)*); shoulder close-up of stone shards in mossy fur; claw close-up."],
 caption=("an enormous cave bear with dark brown fur matted with moss, stone shards jutting from "
 "its shoulders like natural armor, massive claws, and a roaring maw, old, scarred, and "
 "patient, fur #3E332A, moss #5A7A3A, stone shards #6B6F75, claw ivory #D8CFB8, maw red #8A2A20"),
 forbidden_extra=", spine plate rows, clean fur, young unscarred face",
))

# ---------------- BOARS (dire, emberback) ----------------
CARDS.append(dict(
 file="mob-dire-boar.md", name="Dire Boar",
 provenance="card drafted from Cory's Gemini art, Oct 11 2026. Name provisional — Cory's call; original card's Gemini-approved set carried below unchanged",
 role="starter mob — the first fight outside Denshire (forest edge)",
 portrait=("A massive forest boar stands at the forest edge outside Denshire, and it reads "
 "instantly at distance because the silhouette is all shoulders and tusks: a huge front-loaded "
 "wedge, coarse dark bristle mane along the spine, and curved ivory tusks grown to full "
 "crescents at the jaw. It is scarred and battle-worn — old claw marks across the flank, "
 "scarring concentrated on the face and forequarters, the end that meets the fight first "
 "(art-locked). Its breath steams in the cold air. The amber eyes are small, deep, and "
 "uninterested in negotiation: where the brush boar calculates and warns fairly, the dire boar "
 "is the survivor the warnings failed on — it paws the ground, lowers its head, and the lesson "
 "it teaches new players is dodging, because the charge that follows is a straight line with "
 "a mountain on it. It smells of musk, earth, and old blood in the bristles *(derived)*. This "
 "is the first fight outside Denshire, and it is sized to be remembered: the new player's first "
 "scar story, told by the animal that collects them."),
 silhouette=("All shoulders and tusks: a massive wedge, head low, full crescent tusks breaking "
 "the head outline at both sides, a coarse dark mane spiking the spine line. Against its "
 "siblings: the brush boar is this shape's small honest original — tusks only starting to "
 "curve, unscarred, mud to the knees; the emberback is dark with a copper-black metallic ridge "
 "and sparks. The dire boar alone carries full crescents and a survivor's scar archive."),
 never=[
  "A massive forest boar on all fours — quadruped, head low, weight forward, low-slung charging build (locked).",
  "Curved ivory tusks `#D8CFB8` — FULL crescents (locked). The brush boar's just-curving tusks never appear here, and these never shrink.",
  "Scars are the signature (locked) — old claw marks across the flank; scarring concentrates on the face and forequarters (art-locked).",
  "Coarse dark bristle mane along the spine, bristle `#3A332C` (locked).",
  "Hide `#5C5348`, amber eyes `#C77B1E`, scar tissue `#7A3B2E` (locked anchors).",
  "Breath steams in cold air (locked ambient VFX) — a cold/exertion tell, not a power (art-locked ruling).",
  "Rune circle spawn (locked): boars are CALLED through the circle, not wandering in.",
 ],
 not_text=("Not a boar-kin or any kind of person — it is an animal, and it is NOT a person / has no "
 "-kin form. Not a farm pig: no pink skin, no barnyard softness. Not the brush boar grown "
 "careless: the dire boar is bigger, scarred, full-tusked, and it does not run the brush boar's "
 "fair negotiation — its telegraph is shorter and its charge is the whole argument. Not a "
 "monster-boar: no spikes, no armor, no exaggeration past the massive honest frame."),
 anatomy=("Massive, honestly *(locked)*: shoulder at roughly a standing human's mid-thigh-to-hip "
 "height *(derived — the dire step above the brush boar's knee-to-mid-thigh)*; body length "
 "about two shoulder-heights and more *(derived)*; mass violently forward — neck and shoulders "
 "are the animal, the rear is ballast. Head close-up layer: a big blunt working head; amber "
 "eyes small and deep under a scarred brow; tusks full ivory crescents, the uppers honing the "
 "lowers *(derived dentition)*; snout a rooting disk scarred across the bridge *(derived from "
 "the art-locked forequarter scarring)*. Rig notes (locked in substance): quadruped, standard. "
 "Charge is a straight line at head-low height; tusking is the upward hook at the line's end "
 "*(derived from the locked telegraph)*."),
 parts=[
  ("Head", [
   "base colour: hide `#5C5348`, skin showing grey-brown at the snout, fur short and scarred across the face",
   "eyes: amber `#C77B1E`, small, deep-set under a scarred brow",
   "teeth: lower tusks ivory `#D8CFB8`, FULL CRESCENTS, curved up past the snout line; uppers short whetters *(derived)*",
   "ears: small, pointed, scar-nicked *(derived)*",
   "markings: scarring concentrated on the face (art-locked) — pale scar tissue `#7A3B2E` crossing the brow and snout bridge",
   "asymmetry: the deepest facial scar crosses the LEFT side of the snout *(derived)*",
   "function: a battering ram with a plow on the front — rooting disk, crescent arguments, and the head that lowers before the charge",
  ]),
  ("Body", [
   "base colour: hide anchor `#5C5348` (full ramp §3b)",
   "markings: coarse dark bristle MANE along the spine, `#3A332C`; old claw-mark scars across the flank (locked) — parallel pale rakes in the hide",
   "proportions: massive wedge, shoulders the high and heavy end, rear narrower and lighter",
   "asymmetry: the flank claw-rakes run deepest on the RIGHT flank *(derived)*",
   "function: a charging frame — everything about the mass distribution exists to arrive",
  ]),
  ("Legs", [
   "base colour: hide darkening down the leg, bristle sparse",
   "proportions: sturdy, front pair heaviest — the launch and the landing",
   "markings: forequarter scarring continues onto the front legs' tops (art-locked concentration)",
   "function: pistons for one honest straight charge, and the planted stance of an animal that has never been pushed backward",
  ]),
  ("Feet", [
   "hooves: cloven, dark horn, stone-and-earth worn",
   "dewclaws: set behind *(derived)*",
   "function: grip for the charge line — the pawing telegraph digs the start of it",
  ]),
  ("Tail", [
   "base colour: hide-toned, thin, dark tuft at the end *(derived)*",
   "carriage: hangs straight, switches when the pawing starts *(derived)*",
   "function: the second dial of the telegraph — tail, paw, lowered head: the three-part warning new players learn here",
  ]),
  ("Tusks", [
   "base colour: ivory anchor `#D8CFB8`, shaded at the base, worn bright at the tips *(derived ramp)*",
   "proportions: FULL CRESCENTS (locked) — the largest tusks in the boar family, honestly grown",
   "asymmetry: the LEFT tusk carries a chip near the tip, old and worn smooth *(derived)*",
   "function: the argument at the end of the charge line, and the trophy the drops are made of",
  ]),
 ],
 presence=("Habitat (locked): forest edge outside Denshire. Pack/solo (locked): solo, "
 "occasionally paired (mate). Attack telegraph (locked): paws the ground, lowers head — then "
 "charges in a straight line. New players learn dodging here. The fight, played out *(derived "
 "expansion)*: the telegraph is readable from across the clearing on purpose — this is a "
 "teacher, but a dire one: the charge is faster and the recovery shorter than the brush boar's, "
 "and the tusking hook at the end punishes the dodge that stops moving. Spawn (locked): rune "
 "circle — boars are called through the circle, not wandering in (in-world only, never in "
 "modeling shots). Daily pattern *(derived)*: forest-edge rooting at the cool hours, wallow "
 "and shade at midday. Sound: the pawing scrape, the snort, breath steaming in rhythm, and "
 "the charge drumming *(derived)*. Loot hook (locked): tusks (crafting), meat (provisioning)."),
 variants=[
  "**Age — young:** none at Denshire's edge alone — a young dire boar stays with the pair; if rendered, tusks are half-crescents and scars are few *(derived)*.",
  "**Age — old:** the card's canonical animal is the old survivor: scars deepest, tusks fullest, mane coarsest *(derived from the locked battle-worn fact)*.",
  "**Sex:** males the massive solitary form; a paired mate is marginally smaller, same crescents, fewer scars *(derived)*.",
  "**Elite:** none named — the dire boar IS the family's veteran tier; nothing above it but the emberback's separate card *(design statement)*.",
  "**Regional:** this card IS the Denshire forest-edge form; brush boar and emberback are their own cards *(cross-card discipline)*.",
  "**Seasonal/state:** breath steams in cold (locked VFX state); summer state is the same animal unsteamed and mud-darker *(derived)*.",
 ],
 scale=("Massive *(locked)*: shoulder at roughly a standing human's mid-thigh-to-hip height "
 "*(derived)* — the charge arrives at hip height with a mountain behind it, which is why "
 "Denshire's first lesson is a dodge."),
 bend=("toward the veteran — scars, steam, and full crescents. The animal stays honest; its "
 "history is the bend."),
 shared=SUID,
 ramps=[
  ramp3("Hide", "#4C443C", "#5C5348", "#6E6455"),
  ramp3("Bristle / mane", "#2E2A24", "#3A332C", "#4A4238", "The mane zone is the darkest hair on the body."),
  "- Tusk: shaded `#C9BCA2` *(derived)* → **anchor `#D8CFB8`** → worn bright `#E8E1CE` *(derived)*.",
  "- Eye: **anchor `#C77B1E`** (amber), constant.",
  ramp3("Scar tissue", "#683026", "#7A3B2E", "#8C4A3A", "Scars are pale against the hide in value, red-brown in hue — healed, never fresh."),
 ],
 regions=[
  "**Spine / mane zone:** coarse dark bristles, longest mid-spine — the silhouette spike.",
  "**Face and forequarters:** scarring concentrated here (art-locked) — the end that meets the fight first.",
  "**Flanks:** the claw-rake archive — parallel old rakes, pale in the hide.",
  "**Belly:** paler, sparser hide *(derived)*.",
  "**Head and snout:** hair shortest; snout disk bare, dark, wet at the rim, scarred across the bridge.",
  "**Legs:** hide darkening down; no mud knee-line (that is the brush boar's signature, and it does not cross over) *(cross-card discipline)*.",
 ],
 life=("Scars accumulate with age — coverage and depth are the veteran parameter, placed "
 "face-first per the art lock. Tusk length is the second clock: crescents only on a survivor. "
 "Sex per §1 Variants. State: steam-breath is a cold-state VFX; wallow mud is a temporary "
 "roughness state, never the brush boar's locked knee-line *(derived)*."),
 shader=("Bristle mane: coarse anisotropic sheen — a rim line when backlit. Hide: low semi-sheen; "
 "scar tissue slightly glossier than hide, drier than wet — healed skin spec *(derived)*. "
 "Snout wet gloss. Eyes: catchlight, no emissive (none locked). Ear rims: faint SSS. Steam "
 "breath: VFX, never shader. Must NOT: no fresh-blood gloss on scars, no glossy show coat, no "
 "pink skin."),
 albedo_from="the shared suid detail set",
 normal="shared suid detail + mane clump sculpt; scar rakes in the scar mask channel",
 rough="zoned — hide mid, bristles high, snout low (wet), scars mid-low",
 sss="ear rims only",
 emissive="none — this card locks no glow",
 budget="common mob — 1024 set, starter-landmark class: the crescent tusks and flank rakes must read at 1024; both are silhouette/mask features, so they will.",
 detail_passes=["head close-up showing tusk curve and facial scarring (signature, from the original card); shoulder scar texture patch; hoof close-up."],
 caption=("a massive forest boar, scarred and battle-worn, with a coarse dark bristle mane along "
 "its spine, curved ivory tusks, and breath steaming in the cold air, amber eyes, a low-slung "
 "charging build, bristle #3A332C, hide #5C5348, tusk ivory #D8CFB8, amber eyes #C77B1E, scar tissue #7A3B2E"),
 forbidden_extra=", just-curving small tusks, unscarred hide, mud knee-line, fresh wounds",
 art=("## Approved reference art (carried from the original card)\n\n"
 "Reference files (in `art/gemini-approved/`):\n"
 "- `dire-boar.jpg` — studio render: huge tusked boar, scarred hide, breath steaming.\n"
 "- `dire-boar-illustrated.jpg` — illustrated-style variant in forest scenery over a boar rune circle.\n\n"
 "New details the art adds:\n"
 "- Scarring concentrates on the face and forequarters — the end that meets the fight first.\n"
 "- Steam-breath reads in stills; in game terms it is a cold-air/ exertion tell, not a power."),
))

CARDS.append(dict(
 file="mob-emberback.md", name="Emberback",
 provenance="original card Oct 2026 (thin format)",
 role="dry brush, summer fields · levels 5–8 · fantasy territorial (boar family)",
 portrait=("A dark boar works the dry summer brush, and the danger is along its spine: a ridge of "
 "metallic copper-black bristles standing off the back, iron-rich, and when it paws the ground "
 "the sparks wink along the ridge — small, bright, and entirely too close to dry grass. The hide "
 "is the darkest in the boar family, a deep forest brown gone near-black, and the wedge is the "
 "family wedge: heavy front, low head, a working animal. The eyes are ember-red — the family's "
 "only red eyes — deep-set under the brow, and they fix the way a brush boar's eyes fix, because "
 "the emberback keeps its sibling's calculator nature (territorial, warning first) with one "
 "addition: it is a fire hazard with legs. Farmers fear it more than wolves — a wolf never "
 "burned a harvest standing. In rain it is merely a boar, which is still plenty; in a dry "
 "August it is a weather event. It smells of hot iron, dust, and singed brush *(derived)*."),
 silhouette=("The family wedge, darkest of the three: heavy front, low head, and a ridge line "
 "that catches light metallically — copper glints along the spine where the brush boar's ridge "
 "is matte dark and the dire boar's mane is coarse. Against its siblings: no full crescent tusks "
 "(dire), no mud knee-line (brush) — the emberback's tells are the copper-black metallic ridge "
 "and, when it paws, the sparks winking along it."),
 never=[
  "A dark boar on all fours — quadruped, head low, weight forward, territorial as its brush sibling.",
  "A ridge of METALLIC copper-black bristles (locked) — metallic sheen in the ridge only, `#8A5A34` copper over dark.",
  "Sparks wink along its spine as it paws the ground (locked) — small impact sparks, never flame, never a burning back.",
  "Hide darkest in the family, anchor `#3E332A` — never the brush boar's honest brown, never grey.",
  "Eyes ember-red `#C74A1E` (locked) — the boar family's only red eyes; pigment and catchlight, not a glow.",
  "Iron-rich bristles spark when it charges dry brush (locked behavior) — the spark needs dry brush and motion; a standing emberback in rain throws none.",
 ],
 not_text=("Not a boar-kin or any kind of person — it is an animal, and it is NOT a person / has no "
 "-kin form. Not a fire elemental and not a demon boar: the sparks are iron on stone and dry "
 "brush, a physics accident the animal carries around — no flame breath, no burning coat. Not "
 "the dire boar: no crescents, no scar archive. Not the brush boar painted dark: the metallic "
 "ridge and the red eyes are a different animal's whole design."),
 anatomy=("The family wedge at brush-boar-plus scale *(derived)*: shoulder at roughly a standing "
 "human's knee-to-mid-thigh height, a fraction heavier than the brush boar *(derived)*; body "
 "length about two shoulder-heights *(derived)*; neck short and thick, head and shoulders one "
 "working unit. Head close-up layer: blunt working head, rooting disk dark and dry-looking "
 "*(derived)*; ember-red eyes small and deep; tusks honest mid-size — further than the brush "
 "boar's start, short of the dire boar's crescents *(derived placement in the family)*. Rig "
 "notes: quadruped, head-low default; the ridge is a density/metallic zone in the suid set with "
 "a lift parameter for the warning display, as the brush boar's; spark emission points sit "
 "along the ridge and at the pawing hoof (§3e) *(derived rig requirements)*."),
 parts=[
  ("Head", [
   "base colour: hide `#3E332A`, the family's darkest; snout disk bare, dark, dry-rimmed *(derived)*",
   "eyes: ember-red `#C74A1E`, small, deep-set, fixing — catchlight, no emissive",
   "teeth: tusks ivory *(derived from the family anchor `#D8CFB8`)*, mid-curve — past the brush boar's start, short of crescents *(derived)*",
   "ears: small, pointed, fringed *(derived, family pattern)*",
   "asymmetry: the LEFT tusk runs a fraction ahead of the right, as the brush boar's does *(derived, family pattern)*",
   "function: a plow and a warning face — the red eyes are the last thing read before the ridge sparks",
  ]),
  ("Body", [
   "base colour: hide anchor `#3E332A` (full ramp §3b)",
   "markings: the ridge — metallic copper-black bristles `#8A5A34` along the spine; belly paler and sparser *(derived)*",
   "proportions: squat family wedge, heavy front, shoulder the high point",
   "asymmetry: the ridge's copper reads strongest LEFT of the spine at the shoulders *(derived)*",
   "function: a battering frame carrying a fire hazard on its back — the body is the boar, the ridge is the weather warning",
  ]),
  ("Legs", [
   "base colour: hide darkening down the leg; dust-pale in dry season *(derived state)*",
   "proportions: short and sturdy, front pair heavier",
   "function: pistons for the charge — and the pawing that strikes the sparks before it",
  ]),
  ("Feet", [
   "hooves: cloven, dark horn, stone-worn bright at the striking edge *(derived)*",
   "function: grip in dry brush — and flint-work: the pawing hoof on stone is where half the sparks are born *(derived)*",
  ]),
  ("Tail", [
   "base colour: hide-toned, thin, dark tuft *(derived, family pattern)*",
   "carriage: switches as patience thins — the calculator's dial, as the brush boar's *(derived)*",
   "function: a mood gauge paired with the ridge: tail and sparks are the two readable dials",
  ]),
  ("Bristle Ridge", [
   "base colour: copper-black metallic, anchor `#8A5A34` over a dark base *(derived layering of the locked colors)*",
   "surface: metallic sheen (metalness in the ridge zone only, §3e), bristles coarse and iron-rich",
   "sparks: `#E87A1E` (locked) — winking along the ridge as it paws; emission is VFX keyed to pawing/charge-in-dry-brush, never idle",
   "asymmetry: spark density runs highest over the LEFT shoulder *(derived)*",
   "function: a fire hazard worn as a mane — iron-rich growth that turns the charge through dry brush into a line of smolder",
  ]),
 ],
 presence=("Habitat: dry brush, summer fields. Behavior (locked): the brush boar's fire hazard "
 "of a sibling — iron-rich bristles that spark when it charges dry brush; farmers fear it more "
 "than wolves. Fight (locked): charges leave a line of smolder in dry grass; in rain it is "
 "merely a boar, which is still plenty. The negotiation *(derived from the sibling's locked "
 "calculator behavior)*: it warns as the brush boar warns — notice, snort, pawing — but its "
 "pawing strikes sparks, so the warning display is also the first fire: a player who lingers "
 "past the line in dry grass fights the boar and then the field. Daily pattern *(derived)*: "
 "shade at the worst heat, brush edges at the cool hours; its wallows are dust, not mud. "
 "Spawn: rune circle, dry-field variant (in-world only). Sound: rooting grunts, the snort, "
 "and the tick-tick of sparks in dry grass after a pass *(derived)*. Drops: spark-bristles "
 "(fire-starters, tool steel), emberback hide."),
 variants=[
  "**Age — young:** ridge dark, copper not yet showing; no sparks — the iron hasn't grown in *(derived)*.",
  "**Age — old male:** copper fullest, ridge longest, the most feared animal in a dry parish *(derived)*.",
  "**Sex:** males larger, ridge stronger, solitary; females in sounders at the brush edge *(derived, family pattern)*.",
  "**Seasonal/state:** the card's canonical state is dry summer (locked habitat). Wet state: no sparks, ridge dark and wet — merely a boar (locked fight fact, as a state).",
  "**Elite:** none named *(design statement, from the card's territorial role)*.",
  "**Regional:** this card IS the dry-brush form; brush boar and dire boar are their own cards *(cross-card discipline)*.",
 ],
 scale=("Family scale *(derived)*: shoulder at roughly a standing human's knee-to-mid-thigh "
 "height — it fights your legs, and in August it fights your whole harvest."),
 bend=("toward hot iron — metallic ridge, ember eyes, and sparks, the family's one flirtation "
 "with the forge. The sparks stay physics, never magic fire."),
 shared=SUID,
 ramps=[
  ramp3("Hide", "#2E2620", "#3E332A", "#4E4136"),
  ramp3("Bristle / ridge", "#6E4526", "#8A5A34", "#A06C40", "Copper over dark: the metallic zone's ramp runs brighter than any other boar ridge."),
  "- Spark: **anchor `#E87A1E`** — a VFX color, not a surface ramp; it appears only in emission.",
  "- Eye: **anchor `#C74A1E`** (ember-red), constant — pigment, never emissive.",
 ],
 regions=[
  "**Spine / ridge zone:** the metallic zone — copper-black bristles, metalness up, spark emission points along it.",
  "**Flanks:** darkest hide in the family, hair at working length, dry-dust pale in season *(derived)*.",
  "**Belly:** paler, sparser *(derived)*.",
  "**Head and snout:** hair shortest; snout disk bare and dark; eyes ember-red under the brow.",
  "**Legs:** hide darkening down; NO mud knee-line — the emberback's wallows are dust (cross-card discipline vs the brush boar) *(derived)*.",
  "**Rear:** lightest zone of the wedge, tail switching the flies off *(derived)*.",
 ],
 life=("Age: the copper is the clock — iron content of the ridge is a ramp/metalness parameter "
 "that peaks in the old male. Scars: brush-country wear only, light — the scar archive belongs "
 "to the dire boar *(cross-card discipline)*. Sex per §1. State: wet kills the sparks and "
 "dulls the ridge metalness (wetness response); dry restores both."),
 shader=("Ridge: metalness raised in the ridge zone only — the one metallic fur in the family, "
 "with anisotropic sheen; light rakes copper off it at dawn and dusk. Sparks: VFX emission "
 "keyed to pawing and dry-brush charge, color `#E87A1E`. Eyes: catchlight on red pigment, no "
 "emissive. Hide: low semi-sheen. Smolder line in grass is a fight VFX/decal, not a shader on "
 "the animal. Must NOT: no flame, no burning coat, no emissive eyes, no whole-body metalness."),
 albedo_from="the shared suid detail set",
 normal="shared suid detail + ridge clump sculpt; ridge metalness in the ORM metal channel by zone mask",
 rough="zoned — hide mid, ridge mid-low (metal), snout low, dust zones high",
 sss="ear rims only",
 emissive="none on the animal — sparks are VFX (see §3e)",
 budget="common mob — 1024 set. The metallic ridge read must survive at 1024; it is a specular/zone feature, so it will.",
 detail_passes=["ridge close-up showing copper-black metallic bristles; head close-up (ember-red eye, mid-curve tusks); hoof close-up at the striking edge."],
 caption=("a dark boar with a ridge of metallic copper-black bristles, sparks winking along its "
 "spine as it paws the ground, and ember-red eyes, hide #3E332A, bristle #8A5A34, spark #E87A1E, eye #C74A1E"),
 forbidden_extra=", flame, burning coat, full crescent tusks, mud knee-line, pink farm-pig features",
))

# ---------------- DOGS ----------------
CARDS.append(dict(
 file="mob-feral-farm-dog.md", name="Feral Farm Dog",
 provenance="original card Oct 2026 (thin format)",
 role="abandoned farms, road edges · levels 2–3 · pack",
 portrait=("A lean farm dog gone wild picks its way along the road edge by an abandoned farm, "
 "ribs showing through a patched coat — tan gone dirty over the back, dark patches breaking "
 "the flank — and everything about it is a domestic shape with the domestic worn off. One ear "
 "is torn. The collar is long rotted off: there is a line in the neck fur where a collar used "
 "to sit, and nothing else of the farm remains on the animal but the shape of its breed, going "
 "rangy. The eyes are brown and too intelligent for comfort — this animal knows what a person "
 "is, what a farm is, what a door means, and has decided all three are in its past. It runs in "
 "threes and fours. One barks and holds your attention, a performance of noise at a safe "
 "distance, while the others circle — and the barking, you realize late, was the honest part: "
 "it told you exactly where NOT to look. It smells of carrion, dust, and old barn *(derived)*."),
 silhouette=("A rangy domestic outline gone lean: ribs readable through the coat at mid-range, "
 "one torn ear breaking the head outline, tail carried mid and stiff. Against its sibling: the "
 "barrow hound is black, taller, silent, and still; the feral farm dog is patched tan-and-dark, "
 "farm-sized, noisy, and always moving. Against the timber wolf: smaller, patch-marked, and "
 "domestic in proportion — a dog's head on a dog's frame, starved rangy, never the wolf's wild length."),
 never=[
  "A lean farm dog on all fours — quadruped, body horizontal, head at animal height; domestic proportions gone rangy, never wolf proportions.",
  "Ribs showing (locked) — the lean is structural, readable through the coat.",
  "One ear torn (locked) — the same ear in every view; both ears whole is the wrong dog.",
  "Collar long rotted off (locked) — NO collar on the animal; at most a wear-line in the neck fur *(derived expression)*.",
  "Coat `#7A6A52` with patches `#4A423A` (locked anchors) — patched tan-and-dark, never solid black (barrow hound), never grey wolf zoning.",
  "Eyes brown `#5A4632` (locked) — never coal-lit (barrow hound), never amber (timber wolf).",
  "One barks and holds your attention while the others circle (locked behavior) — the pack read is noise in front, silence behind.",
 ],
 not_text=("Not a dog-person, not a biped — it is an animal, and it is NOT a person / has no -kin form. "
 "Not a wolf: domestic proportions, patch coat, farm scale. Not the barrow hound: it scavenges "
 "and yaps where the hound keeps and is silent. Not a pet waiting to be rescued — it has gone "
 "wild, and the card's sadness (the named collar drop) is flavor, not a taming mechanic. Not "
 "rabid or diseased: hunger and freedom, not sickness."),
 anatomy=("Farm-dog scale *(derived)*: shoulder at roughly a standing human's knee-to-mid-thigh "
 "height — smaller than any wolf in the bible; body length in proportion, a dog's compact frame "
 "stretched lean by hunger. Head close-up layer: a dog's head, honest breed shape *(derived — "
 "the original card locks no breed; the head is a generic farm dog's, collie-herder in spirit "
 "only)*; brown eyes; one ear torn (locked); teeth a dog's teeth, worn, one canine chipped "
 "*(derived)*. Rig notes: quadruped with the canid gait set, trotting default; the barking "
 "hold is a head-up alert stance (behavior), never a modeling pose; rib read is a frame/coat-"
 "coverage parameter (§3d), not sculpted starvation."),
 parts=[
  ("Head", [
   "base colour: coat `#7A6A52`, muzzle shorter-furred and greying early *(derived)*",
   "eyes: brown `#5A4632`, intelligent, direct — a dog that knows what you are",
   "ears: one upright, ONE TORN (locked) — the torn ear's rim healed and ragged",
   "teeth: a dog's teeth, worn; one canine chipped *(derived)*",
   "markings: a collar wear-line in the neck fur — flattened fur where the collar sat, NO collar (locked: long rotted off)",
   "asymmetry: the torn ear — LEFT or RIGHT locked by the first approved render, then fixed forever *(derived ruling, as the timber wolf's notch)*",
   "function: a con artist's face — the bark and the stare hold the front of a fight it never intends to have there",
  ]),
  ("Body", [
   "base colour: coat anchor `#7A6A52`, patches anchor `#4A423A` breaking the flanks and back (full ramp §3b)",
   "markings: dark patches, asymmetric by design — no two dogs in a pack patched alike *(derived)*",
   "proportions: lean to the ribs (locked), belly tucked hard, frame a farm dog's gone rangy",
   "asymmetry: the largest dark patch sits on the RIGHT flank *(derived)*",
   "function: a hunger frame — everything spent on running the road edges and circling",
  ]),
  ("Legs", [
   "base colour: coat paling down the leg, patches ending above the knee *(derived)*",
   "proportions: dog-length, lean, digitigrade in motion read",
   "function: road legs — distance at a trot, and the circle that arrives behind you",
  ]),
  ("Feet", [
   "paws: dog paws, pads cracked from road work *(derived)*",
   "claws: dark, worn short on stone and packed earth",
   "function: quiet on the circle, loud only when the barker wants them heard",
  ]),
  ("Tail", [
   "base colour: coat-toned, patches ending at the base *(derived)*",
   "carriage: mid-height and stiff in the encounter — never the friendly wag; a feral dog's tail is a signal to its pack, not to you *(derived)*",
   "function: pack semaphore — the circling dogs read each other by it",
  ]),
 ],
 presence=("Habitat: abandoned farms, road edges. Behavior (locked): runs in threes and fours; "
 "one barks and holds your attention while the others circle. Fight (locked): nips at heels — "
 "attacks slow you briefly; kill the barker and the pack's nerve breaks. The fight, played out "
 "*(derived expansion)*: the barker is a role, not the strongest dog — it stands off, loud, "
 "retreating just fast enough to keep you following, while the heel-nips land from behind and "
 "the slow stacks. The counter is in the locked fact: kill the barker, and a pack of "
 "individuals remembers it is individual. Daily pattern *(derived)*: dens in the barn ruins, "
 "road edges at the travel hours, boldest at dusk. Spawn: rune circle, farm-ruin variant "
 "(in-world only). Sound: the bark — placed, purposeful — and otherwise farm-quiet pads "
 "*(derived)*. Drops: mangy pelts; sometimes a collar with a name on it (flavor, sad)."),
 variants=[
  "**Age — young:** smaller, coat less patched, ears whole — born wild on the farm, never collared *(derived)*.",
  "**Age — old:** greyest muzzle, ribs easiest to read, often the barker — experience is loud *(derived)*.",
  "**Sex:** no strong visual axis; slight frame slide *(derived statement)*.",
  "**Pack role — the barker:** not a variant model — a behavior role any adult can hold; the card locks no barker markings *(design statement)*.",
  "**Elite:** none named *(design statement, from the card's pack role)*.",
  "**Regional:** this card IS the farm form; the barrow hound is its own card, not a variant *(cross-card discipline)*.",
 ],
 scale=("Farm-dog scale *(derived)*: shoulder at roughly a standing human's knee-to-mid-thigh "
 "height — it fights your heels, by design and by name."),
 bend=("toward the melancholy — a domestic shape gone wild, served plainly. The sadness is in "
 "the facts, not in any cuteness the render adds."),
 shared=CANID,
 ramps=[
  ramp3("Coat", "#665842", "#7A6A52", "#8E7E66"),
  ramp3("Patches", "#3A342E", "#4A423A", "#5A5348", "Patches are coverage masks over the coat ramp, asymmetric per individual."),
  "- Eye: **anchor `#5A4632`** (brown), constant.",
 ],
 regions=[
  "**Back:** coat at working length, a dark patch breaking the line on most individuals.",
  "**Flanks:** patch country — the flank read is tan-and-dark, never solid.",
  "**Belly:** palest, tucked, fur fine — the ribs read through the whole side wall in raking light *(derived)*.",
  "**Head and neck:** muzzle greying early; the collar wear-line at the neck.",
  "**Legs and feet:** paling down; road-dust at the paws *(derived)*.",
  "**Tail:** coat-toned, stiff-carried.",
 ],
 life=("The torn ear is the sanctioned signature damage; other wear is coat-level — scars under "
 "the patches, a limp the rig never shows at rest *(derived)*. Age/sex per §1 Variants. The rib "
 "read slides with the pack's fortune: a good month fills the frame toward dog-normal; the "
 "canonical render is hungry (locked)."),
 shader=("Fur: rough farm sheen, matte; patches are pigment, identical sheen — a patch must never "
 "read as a different material. Eyes: catchlight only, no emissive (none locked). Nose: dry-ish "
 "gloss, a hungry dog's nose *(derived)*. Ear rim (torn edge): faint SSS when backlit. Must NOT: "
 "no wet drool string, no disease spec, no wolf-grade anisotropic glamour sheen."),
 albedo_from="the shared canid detail set",
 normal="shared canid detail; torn-ear edge in the scar mask channel",
 rough="zoned — coat high-matte, nose mid, pads mid-high",
 sss="ear rims only",
 emissive="none — this card locks no glow",
 budget="common mob — 1024 set, pack class: the patch pattern and torn ear must read at 1024 at pack distance.",
 detail_passes=["head close-up (torn ear, brown eye, collar wear-line); flank patch showing the patch-over-coat read and ribs; paw close-up."],
 caption=("a lean farm dog gone wild with ribs showing, one ear torn, its collar long rotted off, "
 "a patched tan-and-dark coat and brown eyes, coat #7A6A52, patches #4A423A, eyes #5A4632"),
 forbidden_extra=", collars, wolf proportions, solid black coat, coal-lit eyes",
))

CARDS.append(dict(
 file="mob-barrow-hound.md", name="Barrow Hound",
 provenance="original card Oct 2026 (thin format)",
 role="burial mounds, graveyards, old battlefield edges · levels 7–10 · fantasy guardian (dog family)",
 portrait=("At the mound's edge, where there was nothing a moment ago, there is a hound. It does "
 "not arrive — it simply appears, silent on the paw: a lean black hound, taller than any farm "
 "dog, built long and grave-quiet, its coat a black so deep it eats the graveyard's grey light. "
 "Its eyes are like banked coals — dark red-orange, low-lit, the eyes of something that has been "
 "watching barrows longer than the stones have had names. Its breath fogs in any weather. It "
 "does not scavenge graves; it KEEPS them. Leave the dead alone and it never follows — it "
 "watches you past the boundary stones and lets the world resume. Disturb the mound, and the "
 "held breath releases: fast, quiet, and aiming to end it. There is a collar of black iron at "
 "its throat — the one possession in the whole bestiary that is also a key — and nobody, the "
 "card notes dryly, loots a barrow hound."),
 silhouette=("A tall, lean, black vertical of a hound at a mound's edge: longer-legged than any "
 "farm dog, head high for a dog and utterly still, two banked-coal points for eyes. Against its "
 "sibling: black, tall, silent, and motionless where the feral farm dog is patched, farm-sized, "
 "barking, and circling. Against the timber wolf: taller at the shoulder, narrower, head carried "
 "higher — a guardian's silhouette, not a hunter's — and the coal eyes name it at any distance."),
 never=[
  "A lean black hound on all fours — quadruped, body horizontal, head at animal height; taller than any farm dog (locked).",
  "Coat black, anchor `#1E1E22` — the deepest black in the canid cards, never patched, never grey-zoned.",
  "Eyes like banked coals `#C74A1E` (locked) — low-lit red-orange, a banked glow, never bright flame, never brown.",
  "Breath fogging in any weather (locked) — the fog is constant, seasonless, a grave-cold tell.",
  "Silent on the paw (locked) — it simply appears; a barrow hound render that reads 'arriving' has already failed the behavior.",
  "A collar of black iron `#3A3A40` (locked drop/quest fact) — worn by the hound, plain and heavy; it opens one specific door.",
  "It KEEPS the graves (locked) — a guardian's posture: still, watching, at the mound's edge; never scavenging, never digging.",
 ],
 not_text=("Not a dog-person, not a biped — it is an animal, and it is NOT a person / has no -kin form. "
 "Not a hellhound spectacle: no flames, no spikes, no oversized jaws — the dread is in the "
 "stillness and the coals. Not undead: a living guardian with a job older than the graveyard. "
 "Not the feral farm dog gone dark: this animal never scavenged anything in its life. Not a pet "
 "and not tameable — respect is the only interaction it offers, and it is mutual or it is a fight."),
 anatomy=("Taller than any farm dog *(locked)*: shoulder at roughly a standing human's "
 "mid-thigh-to-hip height *(derived)* — wolf height, hound build: narrower chest, longer leg, "
 "head carried higher than a wolf's hunting line *(derived)*. Body long and lean, never "
 "starved — this animal eats, somewhere, something the card does not name *(derived)*. Head "
 "close-up layer: a hound's long head, narrow; coal eyes deep-set, low-lit; ears dark, "
 "close-carried *(derived — no lock; veto point)*; teeth white and even, a guardian's clean "
 "mouth *(derived)*. The black iron collar sits at the throat — plain band, no ornament "
 "*(derived expression of the locked collar)*. Rig notes: quadruped, tall canid set; the "
 "appearance is a spawn behavior (rune circle at the mound, in-world) plus absolute stillness "
 "in the idle — the rig's most important animation is none *(derived)*."),
 parts=[
  ("Head", [
   "base colour: black coat `#1E1E22`, muzzle fur short, nose black and cold-wet *(derived)*",
   "eyes: banked coals `#C74A1E` — low red-orange, faint emissive permitted (locked read: the eyes ARE banked coals; §3e)",
   "ears: dark, close-carried, whole — no tears, no notches *(derived)*",
   "teeth: white, even, shown only in the fight *(derived)*",
   "breath: fogging in any weather (locked) — grave-cold exhale, VFX constant",
   "asymmetry: the LEFT coal-eye banks a fraction dimmer than the right *(derived)*",
   "function: a watchman's instrument — the head turns rarely, and the whole graveyard notices when it does",
  ]),
  ("Body", [
   "base colour: coat anchor `#1E1E22` (full ramp §3b) — unbroken black, no patches, no zoning",
   "proportions: long, lean, tall — the narrowest deep build in the canid cards",
   "asymmetry: a single grey hairline scar along the RIGHT shoulder, old as the stones *(derived)*",
   "function: a boundary made flesh — the body's job is to be the mound's edge, standing",
  ]),
  ("Legs", [
   "base colour: black, unbroken down the leg",
   "proportions: long — the legs are most of the hound's extra height over the farm dog",
   "function: silent travel over grave turf; these legs have never been heard arriving",
  ]),
  ("Feet", [
   "paws: narrow hound paws, dark pads",
   "claws: dark, kept short by stone *(derived)*",
   "function: no print left on frost, no sound on stone — the card's silence is built here *(derived)*",
  ]),
  ("Tail", [
   "base colour: black, long, carried low and still *(derived)*",
   "function: no semaphore, no wag — a guardian's tail says nothing, which is itself the message",
  ]),
  ("Collar", [
   "base colour: black iron `#3A3A40` — plain heavy band, matte, worn smooth at the throat *(derived finish)*",
   "proportions: fits close, no slack, no hang — nothing about it dangles or rings",
   "asymmetry: the band's seam sits LEFT of the throat *(derived)*",
   "function: a key worn as a collar — it opens one specific door (locked); who put it there is a quest question, not an art question",
  ]),
 ],
 presence=("Habitat: burial mounds, graveyards, old battlefield edges. Behavior (locked): the "
 "feral dog's dark mirror — it does not scavenge graves, it KEEPS them; silent on the paw, it "
 "simply appears at the mound's edge, watching; leave the dead alone and it never follows. "
 "Fight (locked): if it must fight, it fights like a held breath released — fast, quiet, and "
 "aiming to end it. Barrows it guards sometimes open for the respectful (quest hooks live "
 "here). The encounter, played out *(derived expansion)*: there is no approach phase — the "
 "player notices it, which is the telegraph; the negotiation is conducted entirely in what "
 "the player does next, and the hound's stillness is the timer. Spawn: rune circle, barrow "
 "variant — it condenses out of the mound's shadow at the circle (in-world only). Sound: none "
 "of its own; the graveyard's sounds stop covering it *(derived)*. Drops (locked): nothing. "
 "Nobody loots a barrow hound. (A collar of black iron, if you must: it opens one specific door.)"),
 variants=[
  "**Age:** none readable — a guardian does not show its years; the grey scar is the only archive *(design statement, derived)*.",
  "**Sex:** no visual axis *(design statement)*.",
  "**Elite:** none — each barrow's hound is singular by fiction; a harder barrow is an older hound, which is a stillness parameter, not a model *(design statement, derived)*.",
  "**Regional:** battlefield-edge hounds run marginally larger than graveyard hounds — a frame slide only *(derived)*.",
  "**Seasonal/state:** none — the breath fogs in any weather (locked); the coat does not change.",
 ],
 scale=("Taller than any farm dog *(locked)*: shoulder at roughly a standing human's "
 "mid-thigh-to-hip height *(derived)* — it meets a kneeling grave-robber eye to eye, which is "
 "the scale the fiction wants."),
 bend=("toward the grave-quiet — black, coals, and fog on an honest hound frame. The bend is "
 "stillness, not spectacle."),
 shared=CANID,
 ramps=[
  ramp3("Coat", "#141416", "#1E1E22", "#2A2A30"),
  "- Eye: dim `#8A3010` *(derived)* → **anchor `#C74A1E`** — a banked range: the coal brightens when the held breath releases *(derived behavior)*.",
  ramp3("Collar (black iron)", "#2E2E34", "#3A3A40", "#48484F"),
 ],
 regions=[
  "**Back and flanks:** unbroken black — the absence of marking is the region note.",
  "**Belly:** black, finer fur, never pale (no canid belly zoning crosses into this card).",
  "**Head:** short fur, coal eyes, fogging breath at the muzzle.",
  "**Neck:** the iron collar's band; fur compressed under it *(derived)*.",
  "**Legs and feet:** black to the pads; no dust, no mud — grave turf leaves nothing on this animal *(derived)*.",
  "**Tail:** black, still.",
 ],
 life=("One grey scar, old (§1 breakdown) — the card's whole damage budget. No age read, no coat "
 "wear: the detail set's grain is present but the animal reads preserved, which is a mask "
 "discipline (wear parameters at minimum), not a separate texture *(derived)*."),
 shader=("Eyes: faint emissive, banked-coal — the one canid glow, locked by the description; "
 "the emissive brightens a fraction in the fight state (the held breath releasing) *(derived "
 "behavior)*. Breath fog: constant VFX. Coat: deep black with the faintest anisotropic rim — "
 "in grey graveyard light the silhouette carries before the surface does. Nose cold-wet gloss. "
 "Ear rims: minimal SSS — this animal reads cold. Must NOT: no flame eyes, no ghost "
 "translucency, no fog pouring from the mouth as a power — the fog is breath, honestly sized."),
 albedo_from="the shared canid detail set",
 normal="shared canid detail; collar as separate iron geometry with its own ORM",
 rough="zoned — coat high-matte, collar mid (worn iron), nose low (wet)",
 sss="minimal — ear rims only, reduced weight (see §3e)",
 emissive="eyes only, banked-coal `#C74A1E`, low intensity (locked read)",
 budget="common mob — 1024 set. The coal eyes and the tall black silhouette must read at 1024; both are emissive/silhouette features, so they will.",
 detail_passes=["head close-up (coal eyes, fogging breath at the muzzle); collar close-up (black iron band); full-side pass emphasizing the tall still silhouette."],
 caption=("a lean black hound taller than any farm dog, with eyes like banked coals, breath "
 "fogging in any weather, and a plain collar of black iron, silent guardian of burial mounds, "
 "coat #1E1E22, eye #C74A1E, collar #3A3A40"),
 forbidden_extra=", flames, spikes, ghost translucency, scavenging poses, barking poses",
))

# ---------------- LAGOMORPHS ----------------
CARDS.append(dict(
 file="mob-meadow-rabbit.md", name="Meadow Rabbit",
 provenance="original card Oct 2026 (thin format)",
 role="meadows, gardens, field edges · levels 1–2 · prey",
 portrait=("A brown meadow rabbit sits in the field edge with its ears up, auditing the sky — "
 "because the ears are always auditing the sky, and the sky is where death usually files its "
 "paperwork for a rabbit. The coat is honest meadow brown, paler at the belly, and behind it "
 "the white tail-flag sits ready: the flag is the whole alarm system, flashed at the bolt. It "
 "freezes, then bolts in zigzags. Every predator card in this bible eats it, and the ecosystem "
 "knows it — the meadow rabbit is the meadow's unit of currency, and its design is a prey "
 "animal rendered with respect: compact, quick, warm brown against the green, with eyes set "
 "to see everything and legs built to make seeing worthwhile. It is the meadow hare's smaller "
 "meadow cousin *(locked kinship)*. It smells of grass and warm fur *(derived)*. Nothing "
 "about it is comic: the zigzag is mathematics, the freeze is a decision, and the white flag "
 "is a signal to every other rabbit in the field — the rabbit is a system, and the system works."),
 silhouette=("A compact brown crouch with two long ears up and a white flag folded behind: the "
 "smallest silhouette in the lagomorph cards. Against its siblings: the burrow buck is bigger, "
 "scarred, and bouncer-built; the snow hare is big, white, and snowshoe-footed; the duskhare is "
 "blue-black and rim-lit. The meadow rabbit alone is plain brown, white-bellied, and small — "
 "the baseline prey animal the other three are departures from."),
 never=[
  "A brown meadow rabbit on all fours — quadruped, body horizontal, head at animal height; prey proportions, never upright.",
  "Fur brown `#7A6248`, belly `#C8BBA8` (locked anchors) — meadow brown, never white, never blue-black.",
  "White tail-flag `#EDEAE2` (locked) — the flag flashes on the bolt; a rabbit rendered without the white tail is the wrong rabbit.",
  "Ears always auditing the sky (locked) — ears up and turning in the idle; ears flat is the bolt or the freeze, never the default read.",
  "Eye dark `#2A2018` (locked) — wide-set prey eyes, never predator-forward.",
  "Freezes, then bolts in zigzags (locked behavior) — the movement signature is part of the identity, not an animation extra.",
 ],
 not_text=("Not a rabbit-person, not a biped — it is an animal, and it is NOT a person / has no -kin "
 "form. Not cute cartoon prey: no oversized head, no big sparkling eyes, no mascot read — it is "
 "a real animal in a food web. Not the meadow hare itself (its larger cousin is a relation, "
 "not this card). Not a pet: nobody's hutch, nobody's trick."),
 anatomy=("Small honest rabbit scale *(derived)*: back at roughly a standing human's ankle-to-"
 "shin height; body a double handful and then some *(derived)*; ears long — a third of the "
 "body's read is ears. Head close-up layer: wide-set dark eyes, split upper lip, incisors "
 "honest and small *(derived)*, nose twitching in the idle (behavior). Hind legs long and "
 "folded — most of the animal's length is launch machinery folded under it *(derived)*. Rig "
 "notes: quadruped, small-prey set: freeze (a true still, ears up), bolt (zigzag gallop), and "
 "the cornered kick; the tail-flag is a separate small mesh that flashes on the bolt *(derived "
 "rig requirements from the locked behavior)*."),
 parts=[
  ("Head", [
   "base colour: brown fur `#7A6248`, muzzle finer and paler toward the belly tone *(derived)*",
   "eyes: dark `#2A2018`, wide-set on the skull sides — prey placement, near-panoramic *(derived placement)*",
   "ears: long, upright, turning independently — always auditing the sky (locked)",
   "teeth: small honest incisors *(derived)*",
   "asymmetry: a single white fleck in the LEFT ear's rim fur *(derived)*",
   "function: a surveillance instrument — ears for the sky, eyes for everything, nose always sampling",
  ]),
  ("Body", [
   "base colour: fur anchor `#7A6248`, belly anchor `#C8BBA8` (full ramp §3b)",
   "markings: belly pale, never climbing the flank; summer dust in the back fur *(derived state)*",
   "proportions: compact crouch, hindquarters the mass, shoulders light",
   "asymmetry: a faint darker saddle patch offset RIGHT of the spine *(derived)*",
   "function: a launch platform wrapped in a camouflage coat — the body's job is to be grass-colored and then gone",
  ]),
  ("Legs", [
   "base colour: fur paling toward the belly tone on the inner leg *(derived)*",
   "proportions: forelegs short and fine; hind legs long, folded, the engine of the animal",
   "function: the zigzag — hind legs built for direction changes that break a stoop's mathematics",
  ]),
  ("Feet", [
   "feet: furred soles, small dark claws *(derived)*",
   "function: grip in grass and garden soil; silent at the freeze, loud only in the bolt's first stride",
  ]),
  ("Tail", [
   "base colour:rgb(255,255,255) `#EDEAE2` (locked) — the flag",
   "proportions: a small round flag, folded down at rest, flashed up on the bolt",
   "asymmetry: none — the flag is a signal, and signals are standardized *(design statement)*",
   "function: the alarm — a white flash that tells every rabbit in the field to run, and draws the eye that was meant for the body",
  ]),
  ("Ears", [
   "base colour: brown outside, pale pink-grey skin inside *(derived)*, rims thin",
   "proportions: long — the tallest part of the silhouette at rest",
   "function: radar for wings — the ears audit the sky so the eyes can work the ground",
  ]),
 ],
 presence=("Habitat: meadows, gardens, field edges. Behavior (locked): freezes, then bolts in "
 "zigzags; the meadow hare's smaller meadow cousin; every predator card in this bible eats it, "
 "and the ecosystem knows it. Fight (locked): a kick if cornered — mostly it is a tutorial in "
 "chasing, and in what else comes to dinner: hunt rabbits at the field edge and the field edge "
 "hunts back. Daily pattern *(derived)*: grazes at the safe hours, freezes at every sky-shadow, "
 "bolts on the real ones; the freeze is skilled — a frozen rabbit in grass is a rumor. Social: "
 "loose meadow company, no warren structure on this card (that is the burrow buck's) *(derived "
 "boundary)*. Spawn: rune circle, meadow variant (in-world only). Sound *(derived)*: silence, "
 "a thump of hind foot as the personal alarm, the scrabble of the bolt. Drops: rabbit meat, "
 "soft pelts (first tailoring), a lucky foot (flavor, allegedly)."),
 variants=[
  "**Age — young:** smaller, ears shorter, freeze held longer — youth trusts the grass more *(derived)*.",
  "**Age — old:** greying at the muzzle, a fraction slower to the bolt and a fraction quicker to start it *(derived)*.",
  "**Sex:** no reliable visual read; slight size slide *(derived statement)*.",
  "**Elite:** none — prey does not produce elites; it produces numbers *(design statement)*.",
  "**Regional:** meadow/garden/field-edge is one form; burrow buck, snow hare, and duskhare are their own cards *(cross-card discipline)*.",
  "**Seasonal/state:** winter coat thicker, same brown — this card never goes white; white is the snow hare's whole design *(derived ruling, cross-card discipline)*.",
 ],
 scale=("Small *(derived)*: back at roughly a standing human's ankle-to-shin height — the meadow's "
 "unit of currency, sized to be eaten by everything and caught by almost nothing."),
 bend=("barely at all — the plainest prey animal in the book, served honestly. Its beauty is a "
 "brown shape in green grass under moving light, or it is nothing."),
 shared=LAGO,
 ramps=[
  ramp3("Fur", "#66543C", "#7A6248", "#8E7558"),
  ramp3("Belly", "#B4A78F", "#C8BBA8", "#DCD2BE"),
  "- Tail-flag: **anchor `#EDEAE2`** (white), constant — the flag does not slide.",
  "- Eye: **anchor `#2A2018`** (dark), constant.",
 ],
 regions=[
  "**Back:** mid-brown, grass-seed flecks in season are dressing in the detail channel, never painted *(derived)*.",
  "**Flanks:** brown easing toward the belly pale at the lower edge.",
  "**Belly:** the pale zone — chest and belly, finer fur.",
  "**Head:** brown, muzzle paler; ear insides pink-grey skin.",
  "**Legs:** hind legs full brown outside, paler inside; forelegs finer and paler.",
  "**Tail:** white, both sides — a flag has no camouflage side *(derived)*.",
 ],
 life=("Wear: ear-rim nicks at low weight from a life of near misses *(derived)* — nothing "
 "heavier; a scarred rabbit is the burrow buck's card. Age/sex per §1 Variants. State: wet "
 "grass darkens the belly and feet via the wetness response; dust state in dry summers."),
 shader=("Fur: soft matte with a warm rim in low sun — prey camouflage is a lighting effect as "
 "much as a color. Ear insides: thin-skin SSS, pink show-through when backlit — the ears glow "
 "a little at dawn, and that is the shader, not emissive. Eyes: strong catchlight (prey eyes "
 "read in grass shadow). Must NOT: no emissive, no glossy pet coat, no cartoon eye shine."),
 albedo_from="the shared lagomorph detail set",
 normal="shared lagomorph detail; ear sculpt in the detail channel",
 rough="zoned — coat high-matte, ear skin mid, nose low (moist)",
 sss="ear insides and rims (thin parts)",
 emissive="none — this card locks no glow",
 budget="junk mob — 512–1024 set (levels 1–2 prey, seen in numbers at distance). The white flag and the ear line must read at the low end; both are silhouette/color-block features, so they will.",
 detail_passes=["head close-up (sky-auditing ears, dark wide-set eye); tail-flag close-up; hind leg close-up showing the folded launch machinery."],
 caption=("a brown meadow rabbit with a pale belly, a white tail-flag, and long ears always "
 "auditing the sky, a small prey animal of meadows and field edges, fur #7A6248, belly "
 "#C8BBA8, tail #EDEAE2, eye #2A2018"),
 forbidden_extra=", oversized head, sparkling cartoon eyes, upright begging poses, pet features",
))

CARDS.append(dict(
 file="mob-burrow-buck.md", name="Burrow Buck",
 provenance="original card Oct 2026 (thin format)",
 role="warren country, meadow banks · levels 3–5 · territorial prey",
 portrait=("The warren's doorman is a big old male rabbit who has decided that rabbits, too, can "
 "have a boss fight — and he is built like the decision: a battle-scarred buck, ears nicked to "
 "ribbon, one eye cloudy, built like a tavern bouncer in a fur coat. The coat is a darker, "
 "heavier brown than the meadow rabbit's, scarred over the shoulders where a life of doorway "
 "arguments has landed. The ears are the archive: nick after nick along both rims until the "
 "edges read as ribbon. One eye is cloudy — milked over, seeing less, and the head turns a "
 "fraction more to compensate *(derived)*. The hindquarters are the weapon system: boxing "
 "kicks with real knockback for its size, delivered from a warren full of bolt-holes it uses "
 "like a teleport network. It thumps warnings. Strangers who stay get the hind feet. It smells "
 "of earth, warren musk, and old fights *(derived)*. Nothing about it is prey-shaped in its own "
 "estimation, and the estimation is usually right — predators take the meadow rabbits. The "
 "buck is the toll."),
 silhouette=("A rabbit, but wrong in the direction of mass: bigger, heavier through the shoulders "
 "and hindquarters, ears ribboned along the rims, sitting at a warren mouth like a door with a "
 "temper. Against its siblings: the meadow rabbit is small, clean-eared, and plain; the snow "
 "hare is white and built for flight; the duskhare is a shadow. The burrow buck alone sits "
 "STILL at a hole and means it — the silhouette read is *bouncer*, and the one cloudy eye "
 "confirms it at mid-range."),
 never=[
  "A battle-scarred buck rabbit on all fours — quadruped, body horizontal, head at animal height; big for a rabbit, bouncer-built (locked in substance).",
  "Ears nicked to ribbon (locked) — both rims worked into ribbon by accumulated nicks; clean ears are the wrong buck.",
  "One cloudy eye (locked) — exactly one; the other eye clear dark `#5A4632`. Two cloudy eyes is a different, sadder animal.",
  "Scars anchor `#A89278` (locked) — pale scar tissue across the shoulders and face, healed and old.",
  "Fur `#6A5138` (locked) — darker and heavier than the meadow rabbit's brown; the two browns never swap.",
  "Boxing kicks with real knockback for its size (locked fight fact) — the hind feet are a weapon system and must be built like one.",
  "A warren full of bolt-holes used like a teleport network (locked) — the buck is never far from a hole, and the render's stance sits at a warren mouth by design.",
 ],
 not_text=("Not a rabbit-person, not a biped — it is an animal, and it is NOT a person / has no -kin "
 "form. (The boxing is a kick delivered from a quadruped stance — hind feet, not fists; any "
 "render of it punching is the drift this lock exists to kill.) Not cute, not a mascot bouncer "
 "— the bouncer line is a build description, not a costume. Not the meadow rabbit aged up: "
 "bigger, darker, scarred, and territorial where that one is small, clean, and gone."),
 anatomy=("Big for a rabbit *(locked in substance)*: back at roughly a standing human's shin "
 "height *(derived)*, body long and heavy for the family; hindquarters overbuilt — the thighs "
 "are the silhouette's mass after the ears *(derived)*. Head close-up layer: broad buck head; "
 "one eye cloudy (milked, opaque-pale over the dark *(derived expression of the locked cloud)*), "
 "the other clear; ears ribboned; muzzle scarred and greying *(derived)*. Rig notes: "
 "quadruped, heavy-prey set: the boxing kick is a hind-foot strike from a sit-back stance; "
 "the warren teleport is a behavior (bolt-hole network), animated as hole-to-hole bursts, "
 "never a magical blink — that effect belongs to the duskhare *(cross-card discipline)*."),
 parts=[
  ("Head", [
   "base colour: fur `#6A5138`, muzzle scarred and greying *(derived)*",
   "eyes: one CLOUDY (locked) — milked opaque over the dark; the other clear, anchor `#5A4632`",
   "ears: long, both rims NICKED TO RIBBON (locked)",
   "teeth: incisors heavier than the meadow rabbit's, honest *(derived)*",
   "markings: pale scars `#A89278` across the brow and muzzle (locked scar fact)",
   "asymmetry: the cloudy eye — LEFT or RIGHT locked by the first approved render, then fixed forever *(derived ruling)*; scar weight heavier on the cloudy side, the side that gets hit *(derived)*",
   "function: a doorman's face — one eye for the world as it is, one for the world as it was, ears archiving every argument",
  ]),
  ("Body", [
   "base colour: fur anchor `#6A5138` (full ramp §3b), darker and heavier than the meadow rabbit's",
   "markings: scar tissue `#A89278` across the shoulders — the doorway archive; belly paler toward the family tone *(derived)*",
   "proportions: heavy through shoulders and hindquarters — bouncer-built (locked in substance)",
   "asymmetry: shoulder scars run deepest on the RIGHT *(derived)*",
   "function: a toll booth with a heartbeat — the body blocks the warren mouth by simply being most of it",
  ]),
  ("Legs", [
   "base colour: fur darkening down the leg",
   "proportions: forelegs stout; hind legs MASSIVE for the family — the knockback is built here",
   "function: the hind feet are the fight: boxing kicks with real knockback for its size (locked)",
  ]),
  ("Feet", [
   "feet: hind feet long, furred, scar-callused *(derived)*",
   "claws: dark, digging-worn",
   "function: kicking, thumping the warning, and digging the network the fight escapes through",
  ]),
  ("Tail", [
   "base colour:rgb(255,255,255) flag, as the family's — greyed and dirtier than the meadow rabbit's *(derived state of the family lock `#EDEAE2`)*",
   "function: still the alarm flag — a doorman's flag, flown at trespassers",
  ]),
  ("Ears", [
   "base colour: fur-toned outside, scar-pale along the rims",
   "surface: nicked to ribbon (locked) — the rim line is a lace of healed tears",
   "function: radar that has been shot at — they still audit the sky, and the warren besides",
  ]),
 ],
 presence=("Habitat: warren country, meadow banks. Behavior (locked): the warren's doorman — "
 "thumps warnings; strangers who stay get the hind feet. Fight (locked): boxing kicks with "
 "real knockback for its size, and a warren full of bolt-holes it uses like a teleport network "
 "— the fight is a door policy enforced by geography: the buck kicks you off the doorstep, "
 "vanishes down a hole, and is behind you out of another, and the warren is the arena and the "
 "weapon both. Daily pattern *(derived)*: the doorstep hours are dawn and dusk; midday it "
 "sits in the mouth's shade, one eye on the field. Social: the warren's senior male — the "
 "meadow rabbits' loose company has, here, a government of one *(derived)*. Spawn: rune "
 "circle, warren variant (in-world only). Sound: the thump — a hind-foot drum the ground "
 "carries *(derived from the locked thump warning)*; otherwise bouncer silence. Drops: buck "
 "pelt (fine), warren-map (flavor: nobody can read it, it's just scratches — his scratches)."),
 variants=[
  "**Age — young:** a buck not yet on the door: ears nicked but not ribboned, both eyes clear, scars few — the card's animal is the end of this slide *(derived)*.",
  "**Age — old:** the card itself; older is not a further variant *(design statement)*.",
  "**Sex:** the card IS the male (locked: 'a big old male'); does of the warren are meadow-rabbit-scaled, finer, unscarred — rendered off the meadow rabbit card with this card's brown *(derived ruling)*.",
  "**Elite:** the buck is the warren's peak by design; no elite above the doorman *(design statement)*.",
  "**Regional:** warren country is one form; meadow rabbit, snow hare, duskhare are their own cards *(cross-card discipline)*.",
  "**Seasonal/state:** winter coat thicker; the cloudy eye never clears with season *(derived)*.",
 ],
 scale=("Big for a rabbit *(locked in substance)*: back at roughly a standing human's shin height "
 "*(derived)* — knee-height consequences in a shin-height package, which is the whole joke and "
 "the whole fight."),
 bend=("toward the grizzled — scars, ribbon ears, and one cloudy eye on an honest rabbit frame. "
 "Character, not comedy."),
 shared=LAGO,
 ramps=[
  ramp3("Fur", "#57432E", "#6A5138", "#7E6544"),
  ramp3("Scar tissue", "#94826A", "#A89278", "#BCA88E"),
  "- Clear eye: **anchor `#5A4632`** (brown); the cloudy eye is the same hue under an opaque milk mask *(derived expression)*.",
  "- Tail-flag: family anchor `#EDEAE2`, greyed by age and dirt in state *(derived)*.",
 ],
 regions=[
  "**Shoulders:** the scar archive — pale tissue through the fur, densest here.",
  "**Back:** heaviest brown, coat coarsest on the animal.",
  "**Flanks:** brown easing down; old scars at low density *(derived)*.",
  "**Belly:** paler, finer — a doorman's belly is still a rabbit's.",
  "**Head:** ribbon ears, cloudy eye, scarred greying muzzle.",
  "**Hindquarters:** the mass — fur over the kick machinery, worn at the hocks *(derived)*.",
 ],
 life=("Scars accumulate across a door-keeping life — coverage is an age parameter, placed "
 "shoulders-first. The ribbon ears are the integral of the same history. The cloudy eye is "
 "fixed, not progressive (locked as one eye). Sex/age per §1 Variants."),
 shader=("Fur: coarse matte, scar tissue slightly glossier and paler — healed skin spec. The "
 "cloudy eye: opaque milk overlay, NO catchlight on that side — the asymmetry of light is the "
 "tell *(derived)*; the clear eye keeps full catchlight. Ear rims: SSS with scar tissue "
 "interrupting the show-through along the nicks *(derived)*. Must NOT: no emissive, no cute "
 "shine, no cartoon cloud-eye sparkle."),
 albedo_from="the shared lagomorph detail set",
 normal="shared lagomorph detail; ear-ribbon and shoulder scars in the scar mask channel",
 rough="zoned — coat high-matte, scars mid, clear eye low (wet), cloudy eye mid (opaque)",
 sss="ear rims (interrupted at nicks)",
 emissive="none — this card locks no glow",
 budget="common mob — 1024 set (territorial prey, a named encounter at the warren). The ribbon ears and cloudy eye must read at 1024; both are silhouette/surface features, so they will.",
 detail_passes=["head close-up (cloudy eye, ribbon ear, scarred muzzle); hind foot close-up; shoulder patch showing scar tissue through the fur."],
 caption=("a battle-scarred buck rabbit with ears nicked to ribbon, one cloudy eye, and a "
 "bouncer's build, the doorman of a warren, fur #6A5138, scars #A89278, eye #5A4632"),
 forbidden_extra=", punching fists, upright boxing stance, clean ears, two cloudy eyes, cute features",
))

CARDS.append(dict(
 file="mob-snow-hare.md", name="Snow Hare",
 provenance="original card Oct 2026 (thin format)",
 role="snowfields, winter woods · levels 9–11 · prey",
 portrait=("A big white hare sits in the winter woods like a piece of the snow that is listening: "
 "white from nose to flag, black only at the ear-tips, with feet like snowshoes — broad, "
 "fur-spread, built to run on top of a world that swallows boots. Its eyes have seen owls: "
 "wide, dark-amber, set for a panorama of white death, and they miss nothing that moves against "
 "the snow. It flees beautifully — the card's phrase, and a design law: the burst from cover "
 "is a white arc over white ground, visible mostly as motion and shadow, gone before the "
 "second heartbeat. And it is living bait: where hares burst from cover, something that eats "
 "hares is near. The hare is the snowfield's alarm bell, and experienced players read a "
 "bursting hare the way sailors read birds leaving water. Up close — you will not be up "
 "close — it is the largest of the hare kind in the book, leggy and deep-chested under the "
 "white, an athlete rendered in the color of its own racetrack."),
 silhouette=("A white hare-shape on white ground: the read is motion, shadow, and two black "
 "ear-tips. In stillness it nearly deletes itself — which is the design. Against its siblings: "
 "white and big and snowshoe-footed where the meadow rabbit is brown and small; built to flee "
 "where the burrow buck is built to stand; solid and honest where the duskhare is a patch of "
 "darker dark. The ear-tips are the only guaranteed visual: two black points, auditing."),
 never=[
  "A big white hare on all fours — quadruped, body horizontal, head at animal height; the largest lagomorph build in the book *(derived from the locked 'big')*.",
  "Fur white `#EDEAE2` (locked) — snow white with the family's warmth in it, never blue, never grey.",
  "Black ear-tips `#2A2A2E` (locked) — the tips only; black creeping down the ear is drift.",
  "Feet like snowshoes (locked) — broad, fur-spread hind feet, visibly wider than the family's.",
  "Eyes `#5A3428` (locked) — dark amber-brown, with the seen-owls read: wide, scanning, never calm *(derived expression)*.",
  "Living bait (locked behavior): where hares burst from cover, something that eats hares is near — the burst is an ecosystem signal, not just an escape.",
 ],
 not_text=("Not a hare-person, not a biped — it is an animal, and it is NOT a person / has no -kin "
 "form. Not cute winter decor: it is prey at levels 9–11, where the things that eat it are "
 "serious. Not the meadow rabbit in a white coat: bigger, leggier, snowshoe-footed, a winter "
 "athlete. Not an arctic fantasy creature: no ice crystals, no glow — camouflage and speed are "
 "the whole magic."),
 anatomy=("Big for a hare *(locked in substance)*: back at roughly a standing human's shin-to-"
 "knee height *(derived)*; body long, deep-chested; hind legs the longest in the family "
 "*(derived)*. Head close-up layer: wide-set dark-amber eyes; ears long, white, black only at "
 "the tips; nose leather pink-grey under the fur *(derived)*. The snowshoe feet: hind feet "
 "broad with fur spread between the toes — geometry + fur coverage, the card's mechanical "
 "signature *(derived expression of the locked fact)*. Rig notes: quadruped, prey set: freeze "
 "(in snow, a deletion), burst (the beautiful flee — a long white gallop with direction "
 "changes), cornered kick. The burst's read is motion and cast shadow; the rig carries a "
 "shadow-clean gallop *(derived)*."),
 parts=[
  ("Head", [
   "base colour:rgb(255,255,255) fur `#EDEAE2`, muzzle fine white",
   "eyes: dark amber-brown `#5A3428`, wide-set, scanning — eyes that have seen owls (locked in substance)",
   "ears: long, white, BLACK TIPS `#2A2A2E` at the tips only (locked)",
   "teeth: honest incisors, small *(derived)*",
   "asymmetry: the LEFT ear-tip's black runs one shade further down than the right's *(derived)*",
   "function: a white-ground surveillance instrument — on snow, hearing arrives before seeing, and the ears know it",
  ]),
  ("Body", [
   "base colour: fur anchor `#EDEAE2` (full ramp §3b) — white over the whole body, belly the same white *(derived: the belly does not break the camouflage)*",
   "markings: none — the absence of marking IS the design; a marked snow hare is a dead one *(derived ruling)*",
   "proportions: big, deep-chested, hindquarters the engine; the athlete of the family",
   "asymmetry: a single faint grey guard-hair cluster on the RIGHT flank, visible only at arm's length *(derived)*",
   "function: a white arc waiting to happen — the body is camouflage folded around a sprint",
  ]),
  ("Legs", [
   "base colour:rgb(255,255,255), unbroken down the leg",
   "proportions: hind legs longest in the family; forelegs fine",
   "function: the burst — first stride is the whole top speed, on top of the snow",
  ]),
  ("Feet", [
   "feet: LIKE SNOWSHOES (locked) — hind feet broad, toes fur-spread, furred soles",
   "claws: small, dark, mostly hidden in the foot fur *(derived)*",
   "function: surface area as survival — it runs on the crust that swallows its predators' paws",
  ]),
  ("Tail", [
   "base colour:rgb(255,255,255), as the body *(derived from the locked fur)*",
   "function: no flag contrast exists on white — the snow hare's alarm is the burst itself *(derived ruling)*",
  ]),
  ("Ears", [
   "base colour:rgb(255,255,255) outside and in, black at the tips only",
   "proportions: long, held up and turning in the idle — auditing, as the family's ears do",
   "function: owl radar — the ears are why the eyes have only *seen* owls, never met one",
  ]),
 ],
 presence=("Habitat: snowfields, winter woods. Behavior (locked): flees beautifully; living "
 "bait — where hares burst from cover, something that eats hares is near. Fight (locked): "
 "kicks if cornered, which is its whole arsenal and somehow moving. The encounter, played out "
 "*(derived expansion)*: the hare is rarely the fight — it is the information. A burst at the "
 "treeline tells the party the treeline is occupied; a hare that sits tight tells them the "
 "danger is already past the cover line, or hasn't arrived. Daily pattern *(derived)*: feeds "
 "at the grey hours under the woods' edge, sits the bright hours in a snow form — a shallow "
 "pressed hollow where only the ear-tips and eyes break the white. Spawn: rune circle, snow "
 "variant (in-world only). Sound *(derived)*: near-silence; the burst is a soft explosion of "
 "snow. Drops: white pelts (fine tailoring), hare meat."),
 variants=[
  "**Age — young:** smaller, ear-tips' black shorter, sits tighter and bursts later *(derived)*.",
  "**Age — old:** the survivors are the fastest studies in the book — no visual elite, just the ones still here *(derived statement)*.",
  "**Sex:** no reliable visual read *(derived statement)*.",
  "**Elite:** none — prey produces numbers, not elites *(design statement, as the meadow rabbit)*.",
  "**Regional:** this card IS the winter form; the meadow rabbit never turns white (cross-card discipline), and the duskhare is its own card.",
  "**Seasonal/state:** the card's canonical state is winter white (locked). A summer state is ruled OUT as a design statement: the snow hare's ground is snow; off-season it is simply elsewhere *(derived ruling — veto point)*.",
 ],
 scale=("Big for a hare *(locked in substance)*: back at roughly a standing human's shin-to-knee "
 "height *(derived)* — and at speed, mostly a rumor with ear-tips."),
 bend=("toward winter minimalism — white on white, where the beauty is the engine's light and "
 "shadow on snow, and the animal borrows all of it."),
 shared=LAGO,
 ramps=[
  ramp3("Fur", "#DCD8D0", "#EDEAE2", "#F7F5F0", "A white ramp — the ends are shadow-white and sun-white, never pigment changes."),
  "- Ear-tips: shaded `#1E1E22` *(derived)* → **anchor `#2A2A2E`** → worn `#38383E` *(derived)* — tips only.",
  "- Eye: **anchor `#5A3428`** (dark amber-brown), constant.",
 ],
 regions=[
  "**Whole body:** one white — region variation is carried by fur length and the light, not by zones *(derived ruling)*.",
  "**Ears:** white, black tips; insides pale pink skin under white fur *(derived)*.",
  "**Feet:** fur longest and broadest — the snowshoe zone.",
  "**Belly:** white, finer — pressed flat in the snow form *(derived)*.",
  "**Head:** white; eyes the only dark points besides the ear-tips.",
 ],
 life=("No scars sanctioned — a scarred snow hare is one that met the thing, and those don't "
 "model *(derived, dark but honest)*. Ear-tip black length is the only age slide. State: snow "
 "loads the back in weather and shakes off in the burst (state parameter)."),
 shader=("Fur: white with strong anisotropic response to low sun — the hare glows at the rim "
 "in dawn light and disappears at noon; the shader, not the pigment, does the camouflage. Ear "
 "insides: SSS pink show-through, the family's thin-skin behavior, strongest here against the "
 "white. Eyes: catchlight. Cast shadow is part of the read — the burst is shadow and motion "
 "(§1). Must NOT: no emissive, no blue tint, no sparkle-ice effect on the fur."),
 albedo_from="the shared lagomorph detail set",
 normal="shared lagomorph detail; snowshoe foot fur sculpt",
 rough="zoned — coat high-matte, ear skin mid, nose low",
 sss="ear insides and rims (thin parts)",
 emissive="none — this card locks no glow",
 budget="junk/prey class at high level — 512–1024 set. The read is silhouette, ear-tips, and motion; the budget serves all three.",
 detail_passes=["head close-up (dark-amber eye, black ear-tip); snowshoe hind foot close-up; full-side pass in the snow-form crouch."],
 caption=("a big white hare with black ear-tips, feet like snowshoes, and wide dark-amber eyes, "
 "a prey animal of snowfields and winter woods, fur #EDEAE2, eartips #2A2A2E, eye #5A3428"),
 forbidden_extra=", grey or brown coat, black creeping down the ears, ice crystals, glow",
))

CARDS.append(dict(
 file="mob-duskhare.md", name="Duskhare",
 provenance="original card Oct 2026 (thin format)",
 role="meadows and forest edge, at dusk · levels 5–8 · fantasy prey (rabbit family)",
 portrait=("At dusk the meadow rabbit's shadow-touched sibling is a moving patch of darker dark "
 "at the forest edge: a long-eared hare of deep blue-black whose fur drinks light, standing "
 "in the gloaming where the eye gives up — and along the edges of the fur, faintly, a silver "
 "rim-light that no lantern in the scene is making, as if the dusk itself were outlining what "
 "it has claimed. Its eyes are like two held stars: pale, steady points in the dark head. It "
 "leaves no tracks across shadowed ground. When it bolts, it bolts THROUGH shadow like the "
 "shadows are doors — blinking a few yards at a time, dark to darker dark, until the field "
 "edge has it. Hunting one teaches tracking by sound, because the eyes are a rumor the ears "
 "have to confirm. Its meat, cooks swear, tastes of evening, whatever that means — the card "
 "keeps the line because the card is right: everything about this animal is the hour it keeps."),
 silhouette=("A hare-shape of darker dark: long ears, crouched launch body, visible mostly by "
 "the silver rim along the fur's edge and the two star-points of its eyes. Against its "
 "siblings: blue-black and rim-lit where the meadow rabbit is brown, the snow hare is white, "
 "and the burrow buck is a scarred door. At true dark it deletes like the snow hare does at "
 "noon — by matching its ground, except its ground is shadow itself."),
 never=[
  "A long-eared hare on all fours — quadruped, body horizontal, head at animal height; hare proportions, never a rabbit-scaled copy.",
  "Fur deep blue-black `#23232E` (locked) — its fur DRINKS light (locked): the coat reads darker than its pigment in any scene light.",
  "Edges of the fur faintly rim-lit silver `#A8B8D8` (locked) — a rim at the silhouette edge only, never a glow across the coat.",
  "Eyes like two held stars `#E8E4DA` (locked) — pale points, steady; the card's one bright read.",
  "Leaves no tracks across shadowed ground (locked) — on lit ground it is an animal; in shadow it is a rumor.",
  "Bolts through shadow like the shadows are doors (locked fight fact) — blinking a few yards at a time; the blink needs shadow at both ends *(derived ruling)*.",
 ],
 not_text=("Not a hare-person, not a biped — it is an animal, and it is NOT a person / has no -kin "
 "form. Not undead and not a ghost: a living, warm, meat-and-fur animal that the dusk has "
 "touched — it can be caught, cooked, and (cooks swear) tasted. Not the snow hare inverted: "
 "the rim-light and the shadow-doors are mechanisms, not a palette swap. Not a shadow-monster: "
 "teeth, kicks, and fear, all hare."),
 anatomy=("Hare scale, long-eared *(locked in substance)*: back at roughly a standing human's "
 "shin-to-knee height *(derived)*; ears the longest in the family *(derived from the locked "
 "'long-eared')*; hind legs launch-built as the family's are. Head close-up layer: star-pale "
 "eyes wide-set; ears long with silver rimming at the edges in any dusk light; muzzle fine, "
 "dark. Rig notes: quadruped, prey set with the blink: the bolt-through-shadow is a "
 "shadow-to-shadow displacement (a few yards, locked) requiring shadow at both ends — the "
 "rig/animation sells it as a dark-to-dark streak, never a magical portal effect *(derived rig "
 "requirements)*. The light-drinking is a shader absorption parameter (§3e), not a black texture."),
 parts=[
  ("Head", [
   "base colour: deep blue-black fur `#23232E`, muzzle finer and darker still *(derived)*",
   "eyes: pale star-points `#E8E4DA` — two held stars (locked); faint emissive permitted (the eyes ARE the read; §3e)",
   "ears: LONG — the family's longest (locked in substance), edges rim-lit silver",
   "teeth: honest incisors *(derived)*",
   "asymmetry: the silver rim runs stronger along the LEFT ear's edge *(derived)*",
   "function: a dusk instrument — star-eyes for the gloaming, ears for everything the eyes give up on",
  ]),
  ("Body", [
   "base colour: fur anchor `#23232E` (full ramp §3b) — blue-black, light-drinking",
   "markings: the silver rim `#A8B8D8` lives at the silhouette edge only (locked) — in a flat modeling light it reads as a faint edge thread, never a stripe",
   "proportions: hare crouch, hindquarters the mass, shoulders light",
   "asymmetry: rim strength varies — strongest at the LEFT shoulder and ear, the side that catches the last light *(derived)*",
   "function: a shadow folded around a sprint — the body's job is to be the darkest patch in any field it crosses",
  ]),
  ("Legs", [
   "base colour: blue-black, rim-lit at the rear edges when it moves *(derived)*",
   "proportions: hind legs long and folded — the blink's launch and landing gear",
   "function: door-to-door travel: shadow, shadow, shadow, gone",
  ]),
  ("Feet", [
   "feet: furred, dark, soft — they leave no tracks across shadowed ground (locked); on lit ground, honest hare prints *(derived boundary)*",
   "function: silence built in — hunting this animal is an ear skill (locked lesson)",
  ]),
  ("Tail", [
   "base colour: dark, the flag drowned — a duskhare's tail does NOT flash white *(derived ruling, cross-card discipline: the white flag belongs to the meadow line)*",
   "function: the alarm is silent here — a thump and a blink, no flag; the warren reads the absence *(derived)*",
  ]),
  ("Ears", [
   "base colour: blue-black outside, dark inside — no pink show-through at dusk *(derived)*",
   "edges: silver rim-light at the ear edges (locked zone)",
   "function: the primary sense — this hare tracks and is tracked by sound (locked: hunting one teaches tracking by sound)",
  ]),
 ],
 presence=("Habitat: meadows and forest edge, at dusk. Behavior (locked): the meadow rabbit's "
 "shadow-touched sibling — its fur drinks light, so at dusk it is a moving patch of darker "
 "dark; it leaves no tracks across shadowed ground. Fight (locked): bolts through shadow "
 "like the shadows are doors, blinking a few yards at a time; hunting one teaches tracking "
 "by sound. The encounter, played out *(derived expansion)*: at full day it is a dark hare, "
 "catchable; at dusk it is a rumor with star-eyes; the hunt is a listening exercise punctuated "
 "by blinks, and a torch changes the board — light deletes the doors. Daily pattern: it IS "
 "the dusk shift — beds in deep shade by day, works the edge at the gloaming *(derived)*. "
 "Social: solitary at the edge, where the meadow company thins *(derived)*. Spawn: rune "
 "circle, dusk variant — the circle reads as a ring of darker dark (in-world only). Sound: "
 "the thump, the soft scrabble, and the small wrong silence where a blink lands *(derived)*. "
 "Drops: dusk pelt (shadow-weave tailoring), duskhare meat (cooks swear it tastes of evening, "
 "whatever that means)."),
 variants=[
  "**Age — young:** smaller, rim fainter, blinks shorter — the doors are narrower for the young *(derived)*.",
  "**Age — old:** rim steadiest, eyes brightest — an old duskhare is two stars and a rumor, fully grown into the hour *(derived)*.",
  "**Sex:** no reliable visual read *(derived statement)*.",
  "**Elite:** none named *(design statement)*.",
  "**Regional:** this card IS the dusk form; meadow rabbit, burrow buck, snow hare are their own cards *(cross-card discipline)*.",
  "**State — light:** the one true axis: in full light it is a dark hare (all mechanisms off); at dusk every signature engages — a light-state parameter set, never two models *(derived from the locked facts)*.",
 ],
 scale=("Hare scale *(derived)*: back at roughly a standing human's shin-to-knee height — sized "
 "to be hunted by ear, because the eyes will not help you."),
 bend=("toward the gloaming — light-drinking fur, silver rims, and star eyes on an honest hare. "
 "The bend is the hour itself; the animal under it stays meat and fur."),
 shared=LAGO + " The light-drinking and rim are shader treatments over the set (§3e).",
 ramps=[
  ramp3("Fur", "#17171F", "#23232E", "#2F2F3D", "A dark ramp by design — the light end is still darker than any sibling's deep end."),
  "- Rim: dim `#7A8CAE` *(derived)* → **anchor `#A8B8D8`** — the rim brightens only at silhouette edges and only in dusk light states.",
  "- Eye: **anchor `#E8E4DA`** (held-star pale), constant.",
 ],
 regions=[
  "**Silhouette edge (all regions):** the silver rim lives here and only here — ears, back line, shoulder.",
  "**Back:** deepest blue-black, drinking the last light.",
  "**Flanks:** dark, rim at the upper edge only.",
  "**Belly:** dark — no pale belly zone crosses into this card *(cross-card discipline)*.",
  "**Head:** dark; the eyes are the only points.",
  "**Feet:** dark and soft — the no-track zone on shadowed ground.",
 ],
 life=("No scars, no age marks sanctioned beyond the variant slides — a duskhare's archive is "
 "kept in sound, not on the body *(derived)*. State is the life axis: light level drives rim, "
 "absorption, tracks, and blink (see §1 Variants)."),
 shader=("Light-drinking: an absorption term on the coat — scene light is eaten at a locked "
 "rate, so the animal reads darker than its albedo in every light; this is the card's central "
 "shader fact and it is a parameter, not a black paint. Rim: a fresnel silver at silhouette "
 "edges, intensity keyed to the dusk light state. Eyes: faint emissive (locked star read). "
 "Ear SSS: suppressed — no pink show-through at dusk (see breakdown). Must NOT: no portal "
 "glow on the blink, no whole-coat emissive, no purple cartoon shadow."),
 albedo_from="the shared lagomorph detail set",
 normal="shared lagomorph detail",
 rough="zoned — coat high (absorption lives in §3e, not roughness), ear skin mid, nose low",
 sss="suppressed by design (see §3e)",
 emissive="eyes, faint, `#E8E4DA`; rim is a fresnel term, not an emissive mask",
 budget="common mob — 1024 set. The rim and the star-eyes are shader/emissive features and read at 1024 in dusk light, where this animal lives.",
 detail_passes=["head close-up (star eyes, long rim-lit ears) rendered in dusk light state; edge pass showing the silver rim at the silhouette; foot close-up."],
 caption=("a long-eared hare of deep blue-black whose fur drinks light, the edges of its fur "
 "faintly rim-lit silver, its eyes like two held stars, a shadow-touched prey animal of the "
 "dusk, fur #23232E, rim #A8B8D8, eye #E8E4DA"),
 forbidden_extra=", white tail-flag, pale belly, portal effects, purple cartoon shadow, ghost translucency",
))

# ---------------- GOATS ----------------
CARDS.append(dict(
 file="mob-crag-goat.md", name="Crag Goat",
 provenance="original card Oct 2026 (thin format)",
 role="hills, cliff paths · levels 9–11 · territorial",
 portrait=("A shaggy grey-white goat stands across the cliff path, owning it — all of it — with "
 "the calm of an animal that has never once been asked to move and found the question "
 "interesting. The coat is shaggy, weather-combed, grey-white over a darker underlayer; the "
 "beard is long and pale, full of the hill's dust. The horns curl like it headbutted a tree "
 "and the tree apologized — tight, hard curls close to the skull, built by a life of forehead "
 "diplomacy. The hooves are black. The eyes are amber with the goat's horizontal pupils, and "
 "they regard you the way a tollkeeper regards weather: you are either paying or falling. It "
 "will discuss ownership with its forehead. On a slope, the fall is the weapon — the goat "
 "knows the path, the path's edges, and exactly how much of both you have noticed."),
 silhouette=("A shaggy mid-sized block on a cliff path: beard breaking the chin outline, tight "
 "horn curls breaking the head outline, coat blowing a little at the edges. Against its "
 "sibling: the ironhorn is iron-grey with horns of dark swirled METAL and sparks at the "
 "hooves; the crag goat's horns are honest horn, grey-brown, curled tight, and its hooves "
 "strike nothing but stone-sense. At path distance the beard and the curls name it."),
 never=[
  "A shaggy grey-white goat on all fours — quadruped, body horizontal, head at animal height; it owns the path standing on it, never rearing in the modeling set.",
  "Coat shaggy grey-white `#9A958C` (locked) — weather-combed shag, never sleek, never iron-grey.",
  "Beard pale `#D8D4CC` (locked) — a full goat beard, the palest zone on the head.",
  "Horns curled tight `#6A625A` (locked in substance: 'horns curled like it headbutted a tree and the tree apologized') — honest horn, hard curls, never metal, never straight.",
  "Hooves black (locked in substance — palette horn tone carries the darks; hooves read black-brown *(derived ruling)*) and eyes amber `#D8B020` (locked).",
  "Headbutt with knockback (locked fight fact) — on a slope, the fall is the weapon; the forehead is built and carried like the tool it is.",
 ],
 not_text=("Not a goat-person, not a biped — it is an animal, and it is NOT a person / has no -kin "
 "form. Not a faun, not a satyr, not a mountain spirit: a goat, with a goat's entire theology "
 "(the path is mine). Not tame — the card's drop line says it plainly: goat cheese comes from "
 "the tame ones; these are not tame. Not the ironhorn: no metal, no sparks, no mine-country "
 "in its diet or its horns."),
 anatomy=("Honest goat scale *(derived)*: shoulder at roughly a standing human's mid-thigh "
 "height; body compact, legs longer than they look under the shag — cliff legs. Head close-up "
 "layer: amber eyes with horizontal rectangular pupils *(derived — real goat anatomy under "
 "the honest law)*; beard pale and long; horns tight-curled, ridged, tips worn *(derived)*; "
 "forehead broad and thick-skulled — the diplomacy surface *(derived)*. Rig notes: quadruped, "
 "cliff set: a planted four-square stance that reads as ownership, the headbutt (a short "
 "driving charge of three strides, never a run), and slope-aware idle — the goat always stands "
 "like the hill is a negotiation it is winning *(derived rig requirements)*."),
 parts=[
  ("Head", [
   "base colour: shaggy coat `#9A958C`, face shorter-haired, beard pale `#D8D4CC`",
   "eyes: amber `#D8B020`, horizontal pupils *(derived)*, tollkeeper-calm",
   "horns: keratin `#6A625A`, TIGHT CURLS close to the skull (locked in substance), ridged, tips worn",
   "beard: pale anchor `#D8D4CC`, long, hill-dust in the lower strands *(derived)*",
   "teeth: honest goat teeth, mostly a rumor behind the beard *(derived)*",
   "asymmetry: the LEFT horn's curl runs a quarter-turn tighter than the right's *(derived)*",
   "function: a forehead with opinions — the head is the path's toll booth, argument, and gate in one",
  ]),
  ("Body", [
   "base colour: coat anchor `#9A958C` (full ramp §3b), shaggy, weather-combed",
   "markings: a darker underlayer shows at the belly and legs where the shag parts *(derived)*",
   "proportions: compact, deep-chested, the mass centered — built to plant and not be moved",
   "asymmetry: the shag parts heavier over the RIGHT shoulder, the windward side on its paths *(derived)*",
   "function: a planted mass — the body's job is to be the path's current owner, visibly",
  ]),
  ("Legs", [
   "base colour: coat shortening down the leg, darker toward the hoof",
   "proportions: cliff legs — longer and finer than the shag suggests, tendon-strong",
   "function: impossible footing made ordinary; these legs are why the fall is YOUR weapon-problem, not its",
  ]),
  ("Feet", [
   "hooves: cloven, BLACK (locked in substance), hard, edges sharp from rock",
   "function: grip on cliff paths — the hoof's edge bites stone the way a crampon wishes it could *(derived)*",
  ]),
  ("Tail", [
   "base colour: coat-toned, short, carried up-flagged as goats carry *(derived)*",
   "function: a small flag of indifference — the goat's tail agrees with the goat: the path is mine",
  ]),
  ("Horns", [
   "base colour: keratin anchor `#6A625A` (full ramp §3b) — grey-brown horn, HONEST, never metal",
   "proportions: tight curls hugging the skull, mass at the base",
   "surface: growth ridges ring the curl; tips worn pale from tree diplomacy *(derived)*",
   "asymmetry: left curl tighter (see Head) — the asymmetry is in the part itself, listed here as its home",
   "function: the crown of the toll booth — display first, weapon second, and the headbutt lands with the forehead between them",
  ]),
 ],
 presence=("Habitat: hills, cliff paths. Behavior (locked): owns the path — all of it; will "
 "discuss this with its forehead. Fight (locked): headbutt with knockback — on a slope, the "
 "fall is the weapon; it teaches ledge awareness. The encounter, played out *(derived "
 "expansion)*: the goat does not charge across the hillside to find you — the path funnels "
 "you to it, the stare sets the terms, and the headbutt is a short, planted, three-stride "
 "argument whose knockback direction the slope decides. Backing off the path — onto the "
 "slope, carefully — ends most negotiations; the goat keeps the path and the point. Daily "
 "pattern *(derived)*: paths at the travel hours, crag shade at midday, the high bedding "
 "ground at night. Social: loose hill company, none of it subordinate *(derived)*. Spawn: "
 "rune circle, crag variant (in-world only). Sound: hoof-tick on stone, the beard-shake, "
 "and the headbutt's single wooden note *(derived)*. Drops: goat horn (carving), goat hide, "
 "goat cheese (from the tame ones — these are not tame)."),
 variants=[
  "**Age — young:** horns are buds and then short spikes — the curl is earned; beard a tuft *(derived)*.",
  "**Age — old:** curls fullest, beard longest, coat greyest — the path's senior owner *(derived)*.",
  "**Sex:** billies heavier in the horn base and beard; nannies finer-curled — parameter slides *(derived)*.",
  "**Elite:** none named — the oldest billy on the path is the slide's top *(design statement)*.",
  "**Regional:** this card IS the honest-horn form; the ironhorn goat is its own card *(cross-card discipline)*.",
  "**Seasonal/state:** winter shag thickens; the coat's grey warms with summer dust (a dust state, §3d) *(derived)*.",
 ],
 scale=("Goat scale *(derived)*: shoulder at roughly a standing human's mid-thigh height — it "
 "fights your balance, and lets the hill fight your health bar."),
 bend=("barely at all — the most self-satisfied ordinary animal in the hills, served plainly. "
 "Its flourish is posture, which costs no milliseconds."),
 shared=CAPRID,
 ramps=[
  ramp3("Coat", "#85807A", "#9A958C", "#AEAAA2"),
  ramp3("Beard", "#C4C0B8", "#D8D4CC", "#ECEAE4", "The beard is always the palest zone on the head."),
  ramp3("Horn (keratin)", "#57514A", "#6A625A", "#7E766C", "Horn, honestly — the ramp never reaches metal."),
  "- Eye: **anchor `#D8B020`** (amber), constant.",
 ],
 regions=[
  "**Back and flanks:** full shag, weather-combed with the prevailing hill wind *(derived)*.",
  "**Belly:** darker underlayer shows; shag longest here *(derived)*.",
  "**Head:** face short-haired; beard pale and long; horns tight.",
  "**Legs:** shag shortening down to the black hooves.",
  "**Tail:** short, flagged, coat-toned.",
 ],
 life=("Horn ridges count the years — ridge count is an age parameter in the sculpt, never a "
 "repaint. Beard length slides with age. Coat wear: a rubbed patch on the shoulder from "
 "crag-scratching *(derived)*. Sex/season per §1 Variants."),
 shader=("Coat: rough shag sheen, strong rim in hill backlight — the shag's edge light is the "
 "beauty. Horn: matte keratin, low sheen, NEVER metalness (the metalness channel is the "
 "ironhorn's whole card). Beard: paler, dust-dry, high roughness. Eyes: catchlight. Ear rims: "
 "faint SSS. Must NOT: no metal horns, no spark, no glossy show-goat coat."),
 albedo_from="the shared caprid detail set",
 normal="shared caprid detail + horn ridge sculpt",
 rough="zoned — coat high, beard highest, horn mid-high (keratin), hooves mid",
 sss="ear rims only",
 emissive="none — this card locks no glow",
 budget="common mob — 1024 set. The beard, the curls, and the planted silhouette must read at 1024; all three are silhouette features, so they will.",
 detail_passes=["head close-up (amber horizontal-pupil eye, tight horn curl, pale beard); horn close-up showing growth ridges; hoof close-up on stone."],
 caption=("a shaggy grey-white goat with a pale beard, black hooves, amber eyes, and horns curled "
 "tight like it headbutted a tree and the tree apologized, owner of a cliff path, coat "
 "#9A958C, beard #D8D4CC, horn #6A625A, eye #D8B020"),
 forbidden_extra=", metal horns, sparks, straight horns, tame/pet features, faun features",
))

CARDS.append(dict(
 file="mob-ironhorn-goat.md", name="Ironhorn Goat",
 provenance="original card Oct 2026 (thin format)",
 role="ore hills, mine country · levels 10–13 · fantasy territorial (goat family)",
 portrait=("The crag goat's forge-bred sibling picks its way down the ore hill, and you hear its "
 "horns before the hill gives it up: a shaggy iron-grey goat whose horns grow METALLIC — dark "
 "swirled metal, grown not smithed — and when it headbutts, they CLANG, a sound mines use as a "
 "warning system. Its beard is full of iron filings, grey strands glittering dully with the "
 "ore it eats. Its hooves strike sparks on stone — small, real, physics sparks, the ore "
 "country's own percussion. It eats ore and poor soil, and its whole body is the mine's "
 "argument made animal: the horns are nearly unbreakable and it knows it, so its forehead "
 "diplomacy runs even shorter than its sibling's — the crag goat owns the path; the ironhorn "
 "owns the hill, the path, and the ring you hear in your teeth afterward. The eyes are the "
 "family amber, horizontal-pupilled, calm as a tollkeeper who has never lost."),
 silhouette=("A shaggy iron-grey block, darker than the crag goat, with horns that catch light "
 "wrong — metallically — and a beard that glitters. Against its sibling: metal horns and "
 "sparking hooves and iron-grey here; honest curled keratin, black hooves, and grey-white "
 "shag there. At mine-country distance the CLANG is the silhouette: you identify this animal "
 "with your ears first, and the card means that as a compliment to the sound team."),
 never=[
  "A shaggy iron-grey goat on all fours — quadruped, body horizontal, head at animal height; the path-owning stance of its sibling, in iron.",
  "Horns of dark swirled METAL `#4A4A52` (locked) — GROWN metal: swirled grain in the horn, never forged smoothness, never keratin.",
  "The horns CLANG when it headbutts (locked) — a sound mines use as a warning system; the ring is part of the card.",
  "Beard full of iron filings (locked) — grey beard, filings glittering dully in the strands.",
  "Hooves striking sparks on stone `#E8A820` (locked) — small physics sparks at the hoof-stone strike, never flame trails.",
  "Coat iron-grey `#6A6A66`, eye amber `#D8B020` (locked anchors) — the coat is GREY, the sibling's is grey-WHITE; the two never swap.",
  "It eats ore and poor soil (locked) — the diet is the mechanism; the animal is a goat, not a construct.",
 ],
 not_text=("Not a goat-person, not a biped — it is an animal, and it is NOT a person / has no -kin "
 "form. Not a metal golem and not a construct: it eats, bleeds, kids, and dies — the horns "
 "are grown tissue with metal in it, the strangest honest biology in the hills. Not the crag "
 "goat with accessories: the metal is in the growth, not on it. Not a smith's product: no "
 "forge made this; the ore hill did."),
 anatomy=("Goat scale, a fraction heavier than the crag goat *(derived)*: shoulder at roughly a "
 "standing human's mid-thigh height; mass centered and planted. The horn mass is real — the "
 "neck is thicker than the sibling's to carry grown metal *(derived)*. Head close-up layer: "
 "amber horizontal-pupil eyes; beard long, grey, filings throughout; horns rising in heavy "
 "curls with a swirled metallic grain — growth rings in metal, like damascus that grew "
 "*(derived expression of the locked 'dark swirled metal')*. Rig notes: quadruped, cliff set "
 "as the sibling's; the headbutt carries a CLANG event on contact (sound + a ring in the "
 "teeth — a haptic/audio fact, §1 Presence); spark emission sits at the hoof-stone contact "
 "points (§3e) *(derived rig requirements)*."),
 parts=[
  ("Head", [
   "base colour: iron-grey coat `#6A6A66`, face shorter-haired, beard grey with filings",
   "eyes: amber `#D8B020`, horizontal pupils *(derived)*, tollkeeper-calm",
   "horns: DARK SWIRLED METAL `#4A4A52` (locked) — heavy curls, grown grain, nearly unbreakable (locked) and it knows it",
   "beard: grey *(derived tone between the sibling's beard and this coat)*, FULL OF IRON FILINGS (locked) — dull glitter in the strands",
   "teeth: honest goat teeth behind a filing-dusted beard *(derived)*",
   "asymmetry: the RIGHT horn's swirl runs one band darker than the left's *(derived)*",
   "function: a bell that butts — the head is a warning system, an argument, and the mine's clock in one",
  ]),
  ("Body", [
   "base colour: coat anchor `#6A6A66` (full ramp §3b) — iron-grey shag, darker than the crag goat's at every point",
   "markings: ore-dust darkening the lower body; a paler saddle of worn shag *(derived)*",
   "proportions: compact, planted, neck thickened for the horn load *(derived)*",
   "asymmetry: ore dust sits heavier on the LEFT flank, its favored rub-wall side *(derived)*",
   "function: a planted mass with a metal crown — the hill's ownership, mineralized",
  ]),
  ("Legs", [
   "base colour: coat darkening down the leg toward the striking hooves",
   "proportions: cliff legs, heavier-tendoned than the sibling's *(derived)*",
   "function: ore-hill footing — and the downward strike that strikes the sparks",
  ]),
  ("Feet", [
   "hooves: cloven, dark, iron-hard at the edge *(derived)* — striking SPARKS on stone `#E8A820` (locked)",
   "function: grip, and percussion: every hard step on bare stone is a small bright punctuation",
  ]),
  ("Tail", [
   "base colour: coat-toned, short, flagged *(derived, family pattern)*",
   "function: the small flag of an animal that has never needed a bigger one",
  ]),
  ("Horns", [
   "base colour: dark swirled metal anchor `#4A4A52` (full ramp §3b)",
   "surface: GROWN metal — swirled grain, growth rings, matte-dark with metallic light response; never polished, never forged-smooth",
   "proportions: heavy curls, mass at the base, thicker than the crag goat's keratin",
   "asymmetry: right horn one swirl-band darker (see Head)",
   "function: the unbreakable argument — and the drop: ironhorn, pre-tempered by goat",
  ]),
 ],
 presence=("Habitat: ore hills, mine country. Behavior (locked): the crag goat's forge-bred "
 "sibling — it eats ore and poor soil, its horns grow metallic, they CLANG when it headbutts, "
 "a sound mines use as a warning system. Fight (locked): headbutt with knockback and a ring "
 "you hear in your teeth; the horns are nearly unbreakable and it knows it. The encounter "
 "*(derived expansion of the sibling's locked lesson)*: as the crag goat's, but the telegraph "
 "is audible from around the hill — miners hear the negotiation start and stop work; the "
 "player learns that in mine country, listening is ledge awareness. Daily pattern *(derived)*: "
 "lick faces and ore scree at the cool hours, exactly where the miners want to be, which is "
 "the territory dispute in its whole form. Spawn: rune circle, ore-hill variant (in-world "
 "only). Sound: the CLANG (locked), hoof-sparks ticking on stone, beard-filing rustle "
 "*(derived)*. Drops: ironhorn (smithing material — pre-tempered by goat), ore-flecked hide."),
 variants=[
  "**Age — young:** horns are dark keratin-dark buds hardening toward metal year by year — the metal is grown into, and a kid's horns do not ring *(derived)*.",
  "**Age — old:** swirl fullest, beard most filed, the CLANG deepest — the hill's senior bell *(derived)*.",
  "**Sex:** billies heavier-horned; nannies finer — slides *(derived)*.",
  "**Elite:** none named *(design statement)*.",
  "**Regional:** this card IS the ore form; the crag goat is its own card *(cross-card discipline)*.",
  "**Seasonal/state:** winter shag thickens; sparks read brightest on dry stone, absent on wet (a state, §3e) *(derived)*.",
 ],
 scale=("Goat scale *(derived)*: shoulder at roughly a standing human's mid-thigh height — it "
 "fights your balance, and the hill hears about it."),
 bend=("toward the forge, grown — metal horns and a filing beard on an honest goat. The bend is "
 "mineral, never mechanical: nothing on this animal was made."),
 shared=CAPRID + " The ironhorn's horns sample the set's metal grain, not keratin.",
 ramps=[
  ramp3("Coat", "#565652", "#6A6A66", "#7E7E7A"),
  ramp3("Horn (grown metal)", "#3A3A40", "#4A4A52", "#5C5C66", "Swirled and dark — the light end is worn metal, never bright steel."),
  "- Spark: **anchor `#E8A820`** — a VFX color at the hoof-stone strike, not a surface ramp.",
  "- Eye: **anchor `#D8B020`** (amber), constant.",
  "- Beard filings: the beard reads between coat `#6A6A66` and horn `#4A4A52` with dull metallic flecks *(derived relation within the locked palette)*.",
 ],
 regions=[
  "**Back and flanks:** iron-grey shag, ore dust low.",
  "**Belly:** darker underlayer, shag long.",
  "**Head:** horns metallic and swirled; beard grey and filed.",
  "**Legs:** darkening down to the striking hooves.",
  "**Tail:** short, flagged, grey.",
 ],
 life=("The metal grows in with age — horn metalness is an age parameter in the ORM, peaking in "
 "the old billy. Filings accumulate in the beard with feeding (a coverage state, shaken out "
 "and renewed) *(derived)*. Sex/season per §1 Variants."),
 shader=("Horns: metalness HIGH with a swirled anisotropy in the detail channel — grown "
 "damascus, matte-dark; roughness mid. Sparks: VFX at hoof-stone contacts, color `#E8A820`, "
 "dry-stone state only. Beard filings: metallic flecks in the mask channel, dull specular. "
 "Coat: rough shag sheen as the sibling's. Eyes: catchlight. Must NOT: no polished steel, no "
 "glowing sparks at rest, no emissive horns, no mechanical seams."),
 albedo_from="the shared caprid detail set",
 normal="shared caprid detail + horn swirl sculpt (growth grain, not forge marks)",
 rough="zoned — coat high, beard high with metal flecks, horn mid with metalness by zone, hooves mid",
 sss="ear rims only",
 emissive="none on the animal — sparks are VFX (see §3e)",
 budget="common mob — 1024 set. The metal horn read (a specular behavior) and the beard filings must survive at 1024.",
 detail_passes=["horn close-up showing swirled grown metal; beard close-up with iron filings; hoof close-up at the strike edge."],
 caption=("a shaggy iron-grey goat with horns of dark swirled metal, a beard full of iron "
 "filings, and hooves striking sparks on stone, owner of an ore hill, coat #6A6A66, horn "
 "#4A4A52, spark #E8A820, eye #D8B020"),
 forbidden_extra=", keratin horns, polished steel, mechanical seams, flame trails",
))

# ---------------- STAGS ----------------
CARDS.append(dict(
 file="mob-forest-stag.md", name="Forest Stag",
 provenance="original card Oct 2026 (thin format)",
 role="forest clearings · levels 4–6 · neutral",
 portrait=("A red-brown stag grazes a forest clearing with the unhurried royalty of an animal "
 "that has settled every argument it intends to have this year: the coat is a deep red-brown "
 "over the body, paler at the belly, and the neck carries the scars of past ruts — pale "
 "furrows in the fur where other stags' arguments landed in other autumns. Its antlers are "
 "still in velvet at the edges: the bone is crowned and mostly clean, but the growing edges "
 "keep their soft, blood-rich covering, a stag at the season's hinge. It grazes. It watches. "
 "The watching is total — the ears work the woods independently, the eyes take the clearing "
 "in sections — and the grazing is a privilege it grants the moment, revocable without "
 "notice. Run at it with a weapon out during the rut and it settles the argument: one charge "
 "that can flatten a low-level player, and then — this is the identity — it disengages. It "
 "never wanted this. The stag is the forest's neutral power: not prey in its own mind, not a "
 "predator in anyone's, a herbivore with a crown and a memory."),
 silhouette=("A tall, crowned horizontal: long legs, a deep body, the head carried high on a "
 "strong neck, and the antler crown breaking the skyline of the clearing. Against its "
 "sibling: the moonhart is pale silver-grey with glowing moon-white velvet, a dusk animal; "
 "the forest stag is red-brown, velvet only at the edges, and a daylight animal. At clearing "
 "distance the crown and the red-brown name it; the rut scars confirm it at mid-range."),
 never=[
  "A red-brown stag on all fours — quadruped, body horizontal, head carried high at animal height; neutral royalty, never a prey crouch.",
  "Coat red-brown `#6E4A30`, belly `#A88A68` (locked anchors) — the red is in the brown, never orange, never silver.",
  "Antlers still in velvet AT THE EDGES (locked) — bone crowned and mostly clean, velvet soft on the growing edges only; a fully velvet crown is the moonhart's read, a fully bare crown is a later season.",
  "Scars of past ruts on its neck (locked) — pale furrows in the neck fur, healed, plural autumns of them.",
  "Antler tone `#C9BBA3`, eye dark `#2A2018` (locked anchors).",
  "It never wanted this (locked behavior): the charge flattens, then it DISENGAGES — a stag that pursues is a broken render of the card.",
 ],
 not_text=("Not a stag-person, not a biped — it is an animal, and it is NOT a person / has no -kin "
 "form. Not a forest god, not a spirit, not a druid's other shape: a big herbivore with a "
 "crown of bone and a long memory. Not prey in presentation — it grazes like it owns the "
 "clearing's peace, because at levels 4–6, it does. Not the moonhart in daylight colors: no "
 "glow, no silver, no dusk mystery."),
 anatomy=("Honest stag scale *(derived)*: shoulder at roughly a standing human's waist-to-hip "
 "height; head carried high — the eyes at a standing human's eye level or above, the crown "
 "well above *(derived)*; legs long and fine below a deep body. Head close-up layer: dark "
 "eyes, wide-set and calm; ears long, mobile; muzzle fine, dark-nosed; the neck thick with "
 "rut muscle and scarred through the fur *(derived expression)*. Antlers: a crown of bone, "
 "velvet at the growing edges — the velvet is living, blood-fed tissue (SSS, §3e), the bone "
 "is clean where it has finished *(derived mechanism of the locked fact)*. Rig notes: "
 "quadruped, tall set: graze (head down), watch (head high, ears working), the rut charge "
 "(crown lowered, one flattening pass), and disengage (a turn and a trot that does not look "
 "back) — the disengage is a required beat, not an optional anim *(derived from the locked "
 "behavior)*."),
 parts=[
  ("Head", [
   "base colour: red-brown fur `#6E4A30`, face finer and darker toward the muzzle *(derived)*",
   "eyes: dark `#2A2018`, wide-set, calm — sections of the clearing taken in turn *(derived)*",
   "ears: long, mobile, working independently",
   "teeth: herbivore teeth, hidden by the graze *(derived)*",
   "asymmetry: a rut scar parts the fur on the LEFT side of the jaw *(derived)*",
   "function: a watchtower that grazes — the head's two jobs are eating and ending arguments, in that order of preference",
  ]),
  ("Body", [
   "base colour: coat anchor `#6E4A30`, belly anchor `#A88A68` (full ramp §3b)",
   "markings: neck scars of past ruts (locked) — pale furrows through the neck fur; belly pale, never climbing the flank",
   "proportions: deep body on long legs, neck strong, the whole animal taller than it is long in first read",
   "asymmetry: rut scars run deepest on the RIGHT side of the neck *(derived)*",
   "function: a neutral power's frame — built to end one argument decisively and then go back to grass",
  ]),
  ("Legs", [
   "base colour: coat darkening slightly down the leg *(derived)*",
   "proportions: long and fine — clearing legs, faster than the body's calm suggests",
   "function: the charge's delivery and the disengage's dignity: one pass, then a trot that does not look back",
  ]),
  ("Feet", [
   "hooves: cloven, dark horn *(derived tone)*",
   "function: quiet on clearing turf; the charge is the only loud thing these feet ever do",
  ]),
  ("Tail", [
   "base colour: coat-toned above, pale flag below *(derived)* — short, deer-short",
   "function: a small signal flag for the herd's edge — the stag's company reads it, you weren't meant to",
  ]),
  ("Antlers", [
   "base colour: bone anchor `#C9BBA3` (full ramp §3b)",
   "surface: clean bone over the crown, VELVET AT THE EDGES (locked) — soft, dark, blood-rich tissue on the growing tips/edges",
   "proportions: a full crown, honestly sized — no fantasy exaggeration *(derived under the honest law)*",
   "asymmetry: the LEFT antler carries one more point's worth of velvet than the right — growth is never even *(derived)*",
   "function: the argument-settler and the rut's résumé — display that has been used, scars below it to prove it",
  ]),
 ],
 presence=("Habitat: forest clearings. Behavior (locked): grazes, watches; if you run at it "
 "with a weapon out during the rut, it settles the argument. Fight (locked): a charge that "
 "can flatten a low-level player, then it disengages — it never wanted this. The encounter, "
 "played out *(derived expansion)*: out of rut, the stag is a clearing fixture — approach "
 "slowly and it grazes on, a neutral presence with a crown; the lesson is that not everything "
 "tall in the woods is a fight. In rut, the watch changes meaning, and the charge, when it "
 "comes, is one honest pass: crown down, full commitment, and then the trot away — the "
 "forest's way of saying the matter is closed. Daily pattern *(derived)*: clearings at the "
 "cool hours, deep shade at midday. Social: a loose herd at the clearing's edge, the stag "
 "its center of gravity *(derived)*. Spawn: rune circle, clearing variant (in-world only). "
 "Sound: grazing quiet, the watch's ear-flicks, and in rut the bellow *(derived)*. Drops: "
 "antlers (trophy + material), venison, stag hide."),
 variants=[
  "**Age — young:** antlers are spikes, then simple forks; no rut scars — the résumé is blank *(derived)*.",
  "**Age — old:** crown heaviest, neck scars deepest, the watch calmest *(derived)*.",
  "**Sex:** the card IS the stag (male); hinds carry no crown, finer neck, same ramp — rendered as a variant slide, never antlered *(derived ruling)*.",
  "**Seasonal — the rut:** the card's canonical hinge state: velvet at the edges, temper short. Post-rut: velvet gone, crown fully clean (a surface state). Deep winter: coat thicker, crown cast by spring *(derived seasonal mechanics)*.",
  "**Elite:** none named — a clearing's old stag is the slide's top *(design statement)*.",
  "**Regional:** this card IS the daylight forest form; the moonhart is its own card *(cross-card discipline)*.",
 ],
 scale=("Stag scale *(derived)*: shoulder at roughly a standing human's waist-to-hip height, "
 "head and crown well above a human's eye line — it looks DOWN at low-level players, briefly."),
 bend=("barely at all — daylight royalty, honest bone and red-brown. The beauty is a crowned "
 "shape in a lit clearing, and the light does it."),
 shared=CERVID,
 ramps=[
  ramp3("Coat", "#5C3C28", "#6E4A30", "#825838"),
  ramp3("Belly", "#94805E", "#A88A68", "#BCA47E"),
  ramp3("Antler (bone)", "#B5A78D", "#C9BBA3", "#DDD2BA", "Velvet at the edges reads darker and warmer over the bone — living tissue, see §3e."),
  "- Eye: **anchor `#2A2018`** (dark), constant.",
 ],
 regions=[
  "**Back and flanks:** full red-brown, coat at working length.",
  "**Neck:** the scar archive — pale furrows through thicker rut fur.",
  "**Belly:** the pale zone, finer fur.",
  "**Head:** finer fur, dark muzzle; ears long.",
  "**Legs:** darkening slightly down, fine.",
  "**Antlers:** bone clean, velvet at the growing edges only.",
 ],
 life=("Rut scars accumulate autumn over autumn — the neck is the archive (coverage parameter). "
 "Velvet state is seasonal (§1 Variants). Coat thickens for winter. Hind variant per §1. No "
 "battle damage sanctioned beyond the rut's own — this animal's fights are formal."),
 shader=("Velvet: subsurface scattering — blood-rich living tissue, warm show-through at the "
 "antler edges when backlit; the card's one SSS showcase outside thin parts. Bone: matte, low "
 "sheen. Coat: warm anisotropic sheen in clearing light. Eyes: catchlight, no emissive (none "
 "locked). Neck scar tissue: paler, slightly glossier. Must NOT: no glowing velvet (that is "
 "the moonhart's lock), no silver anywhere."),
 albedo_from="the shared cervid detail set",
 normal="shared cervid detail + antler sculpt; velvet zone in the thickness mask",
 rough="zoned — coat mid-high, bone mid, velvet mid-low (living tissue), scars mid",
 sss="antler velvet + ear rims (living/thin parts)",
 emissive="none — this card locks no glow",
 budget="common mob — 1024 set. The crown silhouette and the velvet edges must read at 1024; the crown is silhouette, the velvet is a close-up detail the budget protects in the head pass.",
 detail_passes=["head-and-crown close-up (velvet edges, rut-scarred neck, dark eye); antler texture patch; neck scar patch."],
 caption=("a red-brown stag with antlers still in velvet at the edges and scars of past ruts on "
 "its neck, grazing a forest clearing, a neutral power that never wanted the fight, coat "
 "#6E4A30, belly #A88A68, antler #C9BBA3, eye #2A2018"),
 forbidden_extra=", glowing velvet, silver coat, fully velvet crown, pursuing/aggressive poses",
))

CARDS.append(dict(
 file="mob-moonhart.md", name="Moonhart",
 provenance="original card Oct 2026 (thin format)",
 role="deep forest clearings, at dusk · levels 8–11 · fantasy neutral (stag family)",
 portrait=("The forest stag's silver sibling comes to the deep clearings at dusk, moving like "
 "the dusk agreed to hold a shape: a stag of pale silver-grey, tall and crowned, its antlers "
 "crowned in glowing moon-white velvet — the whole crown soft with living tissue that sheds a "
 "faint moonlight, so the animal carries its own small weather of light through the gloaming. "
 "Where the forest stag's velvet is a seasonal edge, the moonhart's is the entire crown's "
 "glory, and it sheds that velvet to the clearing floor as treasure. Hunts that chase it past "
 "dark tend not to come back — nobody knows if that's the hart or the forest. If forced, it "
 "charges like the stag's charge, and then it is simply gone, in a way that involves the light "
 "changing. Mostly it is the forest's way of being watched back: you stand in the clearing at "
 "dusk feeling observed by the trees, and then the trees' feeling resolves, silver and "
 "crowned, at the clearing's far edge."),
 silhouette=("The stag's tall crowned horizontal, in silver: the crown reads first — a soft "
 "moon-white glow in a dusk clearing — then the pale body under it. Against its sibling: "
 "silver-grey and glowing and dusk-bound where the forest stag is red-brown, edge-velveted, "
 "and daylight's. Against everything else in the book: nothing else carries a lit crown. At "
 "full dark the velvet's light is the animal — a crown moving between trees, body optional "
 "in the eye's accounting."),
 never=[
  "A pale silver-grey stag on all fours — quadruped, body horizontal, head carried high; the stag family's frame in silver.",
  "Coat pale silver-grey `#B8BEC4` (locked) — silver, never white (snow), never red-brown (forest stag).",
  "Antlers crowned in GLOWING moon-white velvet `#E8F0FF` (locked) — the whole crown velvet, faintly luminous; the glow is the velvet's, diegetic moonlight, never a hard emissive glare.",
  "Antler bone `#D8DCE2` (locked) shows where the velvet has shed — pale bone under the glow at the crown's base *(derived placement)*.",
  "Eyes `#4A6A8A` (locked) — blue-grey, dusk-calm; the forest stag's dark eyes never appear here.",
  "It comes to clearings AT DUSK (locked) — the hour is part of the animal; a moonhart at noon is a failed render of the fiction, whatever the model looks like.",
  "Moon-velvet is gathered from where it sheds (locked drop fact) — taking it by force has a reputation; the card designs the shedding as the economy.",
 ],
 not_text=("Not a stag-person, not a biped — it is an animal, and it is NOT a person / has no -kin "
 "form. Not a god, not a spirit made flesh, not a quest-giver in stag form: a living animal "
 "the dusk has silvered — it grazes, sheds, fears, and can be hunted, at a reputation. Not "
 "the forest stag bleached: the glowing full-crown velvet and the dusk binding are a "
 "different animal's whole design. Not a light-show: the glow is faint and diegetic — "
 "moonlight, not lantern-light."),
 anatomy=("The stag family's honest scale *(derived)*: shoulder at roughly a standing human's "
 "waist-to-hip height; head high, crown highest — the lit crown at a standing human's height "
 "and above *(derived)*. Legs long, body deep, neck strong — the frame is the forest stag's, "
 "silvered. Head close-up layer: blue-grey eyes, dusk-calm; ears long; muzzle fine, pale. "
 "The velvet: living tissue over the whole crown, thick, soft, faintly luminous — its light "
 "is a low emissive term over an SSS body (§3e), and it sheds in patches to the clearing "
 "floor across the season *(derived mechanism of the locked drop)*. Rig notes: quadruped, "
 "tall set as the sibling's: graze, watch, charge, and the departure — 'simply gone, in a way "
 "that involves the light changing' is a lighting-state exit, rigged as a light-change plus "
 "a trot, never a teleport effect *(derived ruling from the locked fight fact)*."),
 parts=[
  ("Head", [
   "base colour: pale silver-grey fur `#B8BEC4`, face finer, muzzle palest *(derived)*",
   "eyes: blue-grey `#4A6A8A`, wide-set, dusk-calm — being watched back, politely",
   "ears: long, mobile, silver inside *(derived)*",
   "teeth: herbivore teeth behind the graze *(derived)*",
   "asymmetry: the velvet's glow runs a fraction stronger over the LEFT side of the crown, seen from the front *(derived)*",
   "function: a watchtower lit by its own crown — the head carries the clearing's second moon",
  ]),
  ("Body", [
   "base colour: coat anchor `#B8BEC4` (full ramp §3b)",
   "markings: no rut-scar archive sanctioned — the moonhart's neck is clean silver; its fights are not formal, they are final or absent *(derived ruling, cross-card discipline)*",
   "proportions: the stag frame — deep body, long legs, strong neck",
   "asymmetry: a faint darker silver shadow along the RIGHT flank, visible only in the velvet's own light *(derived)*",
   "function: the dusk's held shape — a body for the crown to walk the clearings on",
  ]),
  ("Legs", [
   "base colour: silver-grey, paling down the leg *(derived)*",
   "proportions: long and fine, the family's clearing legs",
   "function: the departure — these legs, plus a change in the light, are how it is simply gone",
  ]),
  ("Feet", [
   "hooves: cloven, pale-dark horn *(derived)*",
   "function: silent on clearing turf at dusk — the watchers hear nothing arrive",
  ]),
  ("Tail", [
   "base colour: silver above, paler below *(derived)*, deer-short",
   "function: a small pale flag for company that may not exist — moonharts are met alone *(derived)*",
  ]),
  ("Antlers", [
   "base colour: bone anchor `#D8DCE2` at the base, VELVET `#E8F0FF` over the crown (locked)",
   "surface: the whole crown in glowing moon-white velvet (locked) — soft, thick, living, faintly luminous",
   "proportions: a full crown, honestly sized as the sibling's *(derived)*",
   "asymmetry: velvet sheds in patches — one patch gone bare on the RIGHT antler in the canonical render, bone showing pale *(derived)*",
   "function: a moon the forest wears — display, light source, and the treasure economy (shed velvet) in one crown",
  ]),
 ],
 presence=("Habitat: deep forest clearings, at dusk. Behavior (locked): the forest stag's "
 "silver sibling — it comes to clearings at dusk, antlers shedding a velvet that glows faint "
 "moonlight; hunts that chase it past dark tend not to come back, nobody knows if that's the "
 "hart or the forest. Fight (locked): if forced, a charge like the stag's, then it is simply "
 "gone, in a way that involves the light changing; mostly it is the forest's way of being "
 "watched back. The encounter, played out *(derived expansion)*: there is usually no "
 "encounter — there is a sighting, at the far edge, in the gloaming, and then a decision the "
 "party makes about its own character. The gathering economy is the design: moon-velvet from "
 "where it sheds, patience as the hunting skill. Spawn: rune circle, dusk-clearing variant — "
 "the circle lights like the velvet (in-world only). Sound *(derived)*: clearing quiet, "
 "graze sounds, and a silence with edges when it leaves. Drops: moon-velvet (top enchanting "
 "material, gathered from where it sheds — taking it by force has a reputation), silver "
 "antler tips."),
 variants=[
  "**Age — young:** crown small, velvet thin and dimmer — the moon is newer *(derived)*.",
  "**Age — old:** crown fullest, glow steadiest, the clearings' oldest rumor *(derived)*.",
  "**Sex:** the card IS the hart (male); hinds are crownless silver, rendered as a variant slide *(derived ruling, as the sibling)*.",
  "**Seasonal — shedding:** the velvet sheds across the season in patches (the drop economy); post-shed, the crown is pale bone and the card's glow is gone until the velvet regrows — a surface state cycle, locked in substance by the shedding drop fact.",
  "**Elite:** none — the moonhart is singular by reputation; elites would cheapen the rumor *(design statement)*.",
  "**Regional:** this card IS the dusk form; the forest stag is its own card *(cross-card discipline)*.",
 ],
 scale=("Stag scale *(derived)*: shoulder at roughly a standing human's waist-to-hip height, "
 "the lit crown above a human's eye line — at dusk, the crown is what you measure it by, and "
 "it measures large."),
 bend=("toward moonlight — silver, glow, and dusk, the family's one excursion into the numinous. "
 "The glow stays diegetic and faint; the animal under it stays an animal."),
 shared=CERVID + " The moonhart's velvet samples the set's velvet detail at full-crown coverage.",
 ramps=[
  ramp3("Coat", "#A4AAB2", "#B8BEC4", "#CCD2D8"),
  "- Velvet: dim `#C8D4EA` *(derived)* → **anchor `#E8F0FF`** — the glow range: faint moonlight, brightening at the crown's growing edges *(derived)*.",
  ramp3("Antler (bone)", "#C4C9CF", "#D8DCE2", "#ECEFF2"),
  "- Eye: **anchor `#4A6A8A`** (blue-grey), constant.",
 ],
 regions=[
  "**Back and flanks:** even silver — the evenness is the region note.",
  "**Neck:** clean silver, no scar archive (see breakdown).",
  "**Belly:** palest silver, finer fur.",
  "**Head:** fine silver fur; eyes blue-grey; ears silver inside.",
  "**Legs:** paling down, fine.",
  "**Antlers:** velvet full-crown, glowing; bone pale where shed.",
 ],
 life=("Velvet cycle is the life axis: growth, glow, shedding in patches, regrowth — coverage "
 "and emissive parameters over the season. No scars sanctioned. Hind variant and age per §1 "
 "Variants. The coat does not change with the velvet cycle."),
 shader=("Velvet: SSS body (blood-fed living tissue) PLUS a low emissive term in moon-white — "
 "the card's locked glow, diegetic: the velvet is a light source and lights the neck and the "
 "clearing floor faintly beneath the crown *(derived behavior)*. Coat: cool anisotropic "
 "sheen, silver in dusk light. Eyes: catchlight, no emissive. Bone: matte pale. Must NOT: no "
 "hard glare, no lantern-bright glow, no sparkle, no glow anywhere but the velvet."),
 albedo_from="the shared cervid detail set",
 normal="shared cervid detail + antler sculpt; velvet thickness in the SSS mask",
 rough="zoned — coat mid-high, velvet mid-low, bone mid",
 sss="antler velvet (full crown) + ear rims",
 emissive="velvet only, moon-white `#E8F0FF`, low intensity (locked glow)",
 budget="common mob — 1024 set. The lit crown is an emissive/silhouette feature and reads at 1024 across a dusk clearing, which is precisely its job.",
 detail_passes=["crown close-up (glowing velvet, one shed patch showing bone); head close-up (blue-grey eye); velvet texture patch."],
 caption=("a stag of pale silver-grey with antlers crowned in glowing moon-white velvet, "
 "coming to a deep forest clearing at dusk, moving like the dusk agreed to hold a shape, "
 "coat #B8BEC4, velvet #E8F0FF, antler #D8DCE2, eye #4A6A8A"),
 forbidden_extra=", red-brown coat, edge-only velvet, hard glare, lantern-bright glow, noon lighting",
))

# ---------------- MOLES ----------------
CARDS.append(dict(
 file="mob-deepmole.md", name="Deepmole",
 provenance="original card Oct 2026 (thin format)",
 role="caves, dig sites, under ruins · levels 7–10 · burrower",
 portrait=("A blind barrel of a mole erupts where the noise was: velvet black-grey fur over a "
 "body built like a digging engine — barrel chest, no visible neck, spade claws on forefeet "
 "wider than the head — and at the front, instead of eyes worth the name, a nose that is a "
 "pink star of feelers, a whole hand of sensing flesh spread where a face should be. It hears "
 "through stone. Fighting near its tunnels invites it; it pops where the noise was, rakes "
 "once with those spades, and at half health it is gone back under to reposition, the tremor "
 "lines in the dust drawing its intentions for anyone watching the floor instead of the walls. "
 "There is no gaze to meet. The star-nose turns toward your boots like a flower toward a sun "
 "it can feel through rock. It smells of deep earth and stone dust *(derived)*. Everything "
 "about it says the underground is not empty — it is occupied, by professionals, and the "
 "surface is just the ceiling of their workplace."),
 silhouette=("A low barrel with spades: a horizontal torpedo of an animal, forefeet wider than "
 "the head, the pink star breaking the front outline like a small pale flower. Against its "
 "sibling: the deepmole is black-grey with a plain pink star; the leymole is violet-grey with "
 "a LUMINOUS star and glyph-shimmer in the fur. At tremor-line distance — which is how you "
 "meet it — the silhouette is the floor moving, and then the barrel, already raking."),
 never=[
  "A blind barrel of a mole on all fours — quadruped, body horizontal, head low at the front; a digging engine, never upright.",
  "Spade claws (locked) — forefeet wider than the head, claws broad and flat for digging, not pointed for show.",
  "Velvet black-grey fur `#3A3A40` (locked) — velvet in texture, black-grey in color, never violet (leymole) and never sleek.",
  "Nose a pink star of feelers `#C88A8A` (locked) — a star of fleshy feelers where the face should be; eyes vestigial and fur-covered *(derived from the locked 'blind')*.",
  "Claws `#D8CFB8` (locked anchor) — pale horn against the dark fur.",
  "It hears through stone (locked behavior) and pops where the noise was; tremor lines telegraph it (locked fight fact) — the floor is its face, and the card's read starts there.",
 ],
 not_text=("Not a mole-person, not a biped — it is an animal, and it is NOT a person / has no -kin "
 "form. Not blind-as-horror: no empty eye sockets, no gouged anything — its eyes are simply "
 "unneeded and furred over by a design that spent the budget on the nose. Not a worm and not "
 "a grub: a mammal, furred, warm, and engineered. Not the leymole: no glow, no glyphs, no "
 "magic in this animal at all — stone and hearing are its whole supernatural, and they are enough."),
 anatomy=("Barrel scale *(derived)*: back at roughly a standing human's shin-to-knee height; "
 "body a short torpedo — length about three head-widths and then the digging shoulders "
 "*(derived)*; mass all forward, in chest and forelegs. Head close-up layer: there is barely "
 "a head — the barrel narrows to the star-nose; eyes pin-small, fur-covered *(derived)*; "
 "ears none external *(derived — real mole anatomy)*; teeth: digging-mammal incisors, "
 "stone-worn *(derived)*. The star: a ring of fleshy feelers around the nostrils, pink, "
 "constantly in motion *(derived behavior of the locked feature)*. Rig notes: quadruped, "
 "burrower set — the burst-up (a floor-breaking eruption), the rake, the dive-back; the "
 "underground reposition is a tremor-line travel state, rendered on the surface as moving "
 "dust lines (locked telegraph) *(derived rig requirements)*."),
 parts=[
  ("Head", [
   "base colour: velvet fur `#3A3A40` over the whole head — the face is fur and nose, nothing else",
   "eyes: vestigial, pin-small, fur-covered (blind — locked in substance)",
   "ears: no external ears *(derived)* — hearing goes through stone and skull, not pinnae",
   "teeth: incisors stone-worn, for roots and grubs and the occasional boot's argument *(derived)*",
   "nose: A PINK STAR OF FEELERS `#C88A8A` (locked) — fleshy feelers radiating around the nostrils, always moving",
   "asymmetry: one feeler on the LEFT side of the star runs shorter — worn by a life of left-leaning turns in the tunnels *(derived)*",
   "function: the whole head is a sensor — the star reads the world the way your hand reads a table in the dark",
  ]),
  ("Body", [
   "base colour: fur anchor `#3A3A40` (full ramp §3b) — velvet, black-grey, dirt-shedding *(derived property)*",
   "markings: none — velvet mole fur takes no markings and keeps no dirt; the tunnel polishes it *(derived)*",
   "proportions: a BARREL (locked in substance) — chest widest, no neck, rear narrowing to the dig's exit",
   "asymmetry: the velvet's nap runs swirled over the RIGHT shoulder from its turning habit *(derived)*",
   "function: a digging engine's hull — everything behind the spades is power and spoil-handling",
  ]),
  ("Legs", [
   "base colour: fur shortest on the forelegs, bare digging skin at the forefeet *(derived)*",
   "proportions: forelegs short, massively muscled, rotated for the spade stroke; hind legs smaller, spoil-kickers",
   "function: the forelegs are the mine; the hind legs are the mine's conveyor",
  ]),
  ("Feet", [
   "feet: forefeet are SPADES (locked) — broad palms wider than the head, turned outward",
   "claws: SPADE CLAWS `#D8CFB8` (locked) — broad, flat, pale horn blades on the forefeet; hind claws smaller *(derived)*",
   "asymmetry: the LEFT spade's outer claw carries a chip from stone *(derived)*",
   "function: digging, raking, and the burst-up — one toolset for all three, which is the mole's whole economy",
  ]),
  ("Tail", [
   "base colour: short, nearly bare, skin dark under sparse fur *(derived)*",
   "function: a rear feeler — the mole reads behind itself with it in the tunnel dark *(derived)*",
  ]),
  ("Star-Nose", [
   "base colour: pink anchor `#C88A8A` (full ramp §3b) — bare sensing flesh",
   "surface: fleshy feelers radiating in a ring, moist, constantly palpating the air and ground",
   "proportions: the star is wider than the muzzle that carries it — the face's whole budget spent here",
   "asymmetry: left feeler shorter (see Head)",
   "function: smell, touch, and seismic sense in one organ — it hears through stone starting here",
  ]),
 ],
 presence=("Habitat: caves, dig sites, under ruins. Behavior (locked): hears through stone — "
 "fighting near its tunnels invites it; it pops where the noise was. Fight (locked): bursts "
 "up with a claw rake, dives back under at half health to reposition; tremor lines telegraph "
 "it. The fight, played out *(derived expansion)*: the arena is the floor — dust lines draw "
 "the mole's travel like a periscope's wake, and the skilled fight is watching the ground, "
 "moving off the lines, and spending your swings in the two seconds the barrel is surfaced. "
 "Noise discipline is the counter: a quiet party is a smaller invitation. Daily pattern: "
 "there is no daily pattern underground — shifts of digging and sleep in the dark's own time "
 "*(derived)*. Social: tunnels are solo tenures with shared deep runs *(derived)*. Spawn: "
 "rune circle, deep-earth variant — and the honest spawn is the floor itself; the circle "
 "marks the call, the burst does the arrival (in-world only). Sound: stone-muffled everything "
 "— the tremor is felt, the rake is the first loud thing *(derived)*. Drops: mole claws "
 "(digging tools, mining), star-nose (alchemist curiosity)."),
 variants=[
  "**Age — young:** smaller barrel, spades narrower, star paler *(derived)*.",
  "**Age — old:** the widest spades in the deep, velvet greying at the muzzle end *(derived)*.",
  "**Sex:** no reliable visual read *(derived statement)*.",
  "**Elite:** none named *(design statement)*.",
  "**Regional:** this card IS the plain deep form; the leymole is its own card *(cross-card discipline)*.",
  "**State — surfaced vs traveling:** the tremor-line state is a behavior, not a variant — one animal, two reads *(design statement)*.",
 ],
 scale=("Barrel scale *(derived)*: back at roughly a standing human's shin-to-knee height, a "
 "torpedo of muscle — it erupts to your knees and rakes like it means your whole leg."),
 bend=("toward the engineering — velvet, spades, and a star for a face. The bend is functional "
 "beauty: every strange thing on this animal is a tool."),
 shared=MOLE,
 ramps=[
  ramp3("Fur", "#2E2E33", "#3A3A40", "#48484F"),
  ramp3("Star-nose", "#B47474", "#C88A8A", "#DCA2A2"),
  "- Claw: shaded `#C9BCA2` *(derived)* → **anchor `#D8CFB8`** → worn bright `#E8E1CE` *(derived)*.",
 ],
 regions=[
  "**Whole body:** one velvet — region variation is fur length and wear, never zones *(derived ruling)*.",
  "**Forequarters:** fur shortest, muscle read strongest — the engine room.",
  "**Star-nose:** bare pink flesh, moist — the only skin that shows.",
  "**Forefeet:** bare digging skin and pale spade claws.",
  "**Tail:** sparse, dark.",
 ],
 life=("Spade claws wear and chip with work — claw condition is the age archive (masks/sculpt "
 "parameters). Velvet stays clean: the tunnel polishes it *(derived)*. Age/sex per §1 Variants."),
 shader=("Velvet fur: dense short-pile sheen — light rolls off it in a soft band as the barrel "
 "turns; the velvet read is a detail-channel property. Star-nose: moist low roughness, SSS "
 "through the feelers (thin flesh, blood close under). No emissive (none locked). "
 "Underground wetness: cave damp darkens nothing — the velvet sheds it *(derived)*; surfaced "
 "in rain, the coat darkens like any fur (wetness response). Must NOT: no glowing nose (that "
 "is the leymole's), no horror eye-sockets, no slime."),
 albedo_from="the shared mole velvet detail set",
 normal="shared mole detail + spade sculpt; star feelers are geometry + normal work",
 rough="zoned — velvet high-matte with pile sheen in §3e, star-nose low (moist), claws mid",
 sss="star-nose feelers (thin flesh)",
 emissive="none — this card locks no glow",
 budget="common mob — 1024 set. The spade silhouette and the pink star must read at 1024; both are shape/color-block features, so they will.",
 detail_passes=["star-nose close-up (the signature); spade forefoot close-up; burst-up study pass showing the barrel breaking ground."],
 caption=("a blind barrel of a mole with spade claws, velvet black-grey fur, and a nose that is "
 "a pink star of feelers, a burrower that hears through stone, fur #3A3A40, claw #D8CFB8, nose #C88A8A"),
 forbidden_extra=", visible eyes, pointed digging claws, violet fur, glowing nose, glyphs",
))

CARDS.append(dict(
 file="mob-leymole.md", name="Leymole",
 provenance="original card Oct 2026 (thin format)",
 role="deep earth near rune sites · levels 9–12 · fantasy burrower (mole family)",
 portrait=("The deepmole's strange sibling comes up where the current surfaces: a mole of soft "
 "violet-grey, blind even by mole standards, whose star-nose is luminous at the tips — each "
 "feeler tipped with a small held light, like a constellation that digs. Its fur carries a "
 "faint glyph-shimmer where it has dug through charged earth: writing made of heat-haze, "
 "shimmering along the flanks in signs that almost resolve, fading and re-forming as the "
 "animal moves through the current. It navigates by the magic in the ground; its tunnels "
 "curve along currents no surface map shows, bending where the ley bends, surfacing where "
 "the runes are. The barrel, the spades, the velvet — the family engineering is all here, "
 "recolored by the deep magic it eats, breathes, and navigates by. It does not know your "
 "boots are there in the way its sibling knows. It knows the current shifted around something "
 "warm and standing, and it comes up to read the disturbance with a nose full of small lights."),
 silhouette=("The mole barrel in violet: spade forefeet, low torpedo body, and at the front a "
 "star of small lights. The glyph-shimmer breaks the flank outline in drifting signs at dark "
 "distances. Against its sibling: violet-grey, luminous star, shimmering glyphs here; "
 "black-grey, plain pink star, and honest silence there. In a dark dig near a rune site, the "
 "leymole is identified by its lights before its shape — a constellation surfacing."),
 never=[
  "A violet-grey mole on all fours — quadruped, body horizontal, head low; the deepmole's barrel and spades, recolored by the ley.",
  "Fur soft violet-grey `#5A5468` (locked) — violet IN the grey, never purple costume, never black-grey (deepmole).",
  "Star-nose LUMINOUS AT THE TIPS `#C88AD8` (locked) — each feeler tipped with light; the star's base is flesh, the tips are lamps.",
  "Faint glyphs shimmering along its fur like heat-haze made of writing (locked) — glyphs in the SHIMMER, drifting and unresolved, never printed runes on the coat, never legible text.",
  "Glyph shimmer color `#8A7AE8` (locked anchor) — violet light, faint, heat-haze behavior.",
  "Blind even by mole standards (locked) — no eyes at all readable; navigation is by the magic in the ground (locked).",
  "It pops where the current surfaces — where the runes are (locked fight fact); noise is the deepmole's invitation, current is this one's.",
 ],
 not_text=("Not a mole-person, not a biped — it is an animal, and it is NOT a person / has no -kin "
 "form. Not a rune-golem or a wizard's familiar: a living mole that eats the deep earth's "
 "magic the way its sibling eats grubs — by digging through it professionally. Not the "
 "deepmole with a glow painted on: the luminous star and the glyph-shimmer are navigation "
 "organs and current-readouts, grown by the habitat. The glyphs are NOT writing to read — "
 "any render with legible runes has failed the lock."),
 anatomy=("The family barrel at deepmole scale *(derived)*: back at roughly a standing human's "
 "shin-to-knee height; torpedo body, digging shoulders, spade forefeet. Head close-up layer: "
 "the head is fur and star, as the sibling's — eyes absent beyond vestige *(locked in "
 "substance: 'blind even by mole standards')*; the star's feelers are tipped with luminous "
 "ends, the tips' glow lighting the ground immediately before the nose *(derived behavior)*. "
 "Rig notes: quadruped, burrower set shared with the deepmole: burst-up, rake, dive-back — "
 "but the travel telegraph differs: where the deepmole draws tremor lines, the leymole's "
 "underground travel shows as the glyph-shimmer brightening through thin ground and the "
 "current stirring *(derived from the locked current-navigation)* — the floor near runes "
 "flickers before it erupts."),
 parts=[
  ("Head", [
   "base colour: soft violet-grey fur `#5A5468` over the whole head",
   "eyes: none readable — blind even by mole standards (locked); the fur closes over the vestige entirely *(derived expression)*",
   "ears: no external ears *(derived, family anatomy)*",
   "teeth: incisors current-stained faintly violet at the edges *(derived)*",
   "nose: a star of feelers, flesh at the base, LUMINOUS AT THE TIPS `#C88AD8` (locked)",
   "asymmetry: the RIGHT side of the star carries one more bright tip than the left — the current favors it *(derived)*",
   "function: a current-sense instrument — the star reads magic the way its sibling's reads stone-borne sound",
  ]),
  ("Body", [
   "base colour: fur anchor `#5A5468` (full ramp §3b) — soft violet-grey velvet",
   "markings: GLYPH-SHIMMER along the flanks (locked) — faint glyphs `#8A7AE8` shimmering like heat-haze made of writing, drifting, never fixed, never legible",
   "proportions: the family barrel — chest widest, no neck",
   "asymmetry: the shimmer runs denser on the LEFT flank, the side that dug the charged seam *(derived)*",
   "function: a hull that displays its navigation — the shimmer is the current, read through the animal",
  ]),
  ("Legs", [
   "base colour: velvet shortest on the forelegs",
   "proportions: forelegs spade-carriers, hind legs spoil-kickers, as the family's",
   "function: digging along the current — the forelegs follow the line the star reads",
  ]),
  ("Feet", [
   "feet: spade forefeet, broad, as the deepmole's (locked by family design)",
   "claws: pale horn, current-claws in the drops — they point (locked drop fact); on the animal they read faintly violet-tipped in the shimmer *(derived)*",
   "asymmetry: the RIGHT fore-claw set runs a fraction more luminous — they point, even at rest *(derived)*",
   "function: digging, raking, and divining — the claws are tools that became instruments",
  ]),
  ("Tail", [
   "base colour: short, sparse-furred, violet-grey skin *(derived)*",
   "function: a rear feeler, as the family's — reading the tunnel behind for current and collapse *(derived)*",
  ]),
  ("Star-Nose", [
   "base colour: flesh violet-pink at the base *(derived blend of the lock)* → luminous tips anchor `#C88AD8`",
   "surface: fleshy feelers, moist, the last joint of each feeler a small lamp",
   "proportions: wider than the muzzle, as the family's star is",
   "asymmetry: right side one tip brighter (see Head)",
   "function: the ley made sensory — smell, touch, and current in one star, lit at the ends",
  ]),
 ],
 presence=("Habitat: deep earth near rune sites. Behavior (locked): the deepmole's strange "
 "sibling — blind even by mole standards, it navigates by the magic in the ground; its "
 "tunnels curve along currents no surface map shows, and its fur carries a faint "
 "glyph-shimmer where it has dug through charged earth. Fight (locked): pops where the "
 "current surfaces, which is to say where the runes are; fighting near a rune site invites "
 "more of them the way noise invites deepmoles. The fight, played out *(derived expansion)*: "
 "the rune site is the arena and the attractant both — every cast near the stones is a knock "
 "on the current, and the leymoles arrive along it; the skilled party fights away from the "
 "runes or accepts the audience. Daily pattern: the current's time, not the sun's *(derived)*. "
 "Social: currents are shared highways — leymoles tolerate each other along a strong line "
 "the way deepmoles never do *(derived)*. Spawn: rune circle, ley variant — at a rune site "
 "the distinction between spawn circle and habitat is academic (in-world only). Sound: "
 "stone-muffled, plus a faint chime when the shimmer peaks *(derived)*. Drops: ley-fur "
 "(enchanting), current-claws (they point — divining tools are made of them)."),
 variants=[
  "**Age — young:** star dimmer, shimmer faintest — the current hasn't written on it yet *(derived)*.",
  "**Age — old:** the most-written animals in the deep — shimmer densest, star brightest, tunnels truest to the current *(derived)*.",
  "**Sex:** no reliable visual read *(derived statement)*.",
  "**Elite:** none named — a leymole on a great current is a state, not a rank *(design statement, derived)*.",
  "**Regional:** this card IS the ley form; the deepmole is its own card *(cross-card discipline)*.",
  "**State — current strength:** the one true axis: star brightness and glyph density track the local current — parameters driven by place, never two models *(derived from the locked facts)*.",
 ],
 scale=("Family barrel scale *(derived)*: back at roughly a standing human's shin-to-knee "
 "height — it erupts at your knees carrying small lights and old writing."),
 bend=("toward the numinous underground — luminous star, drifting glyphs, violet velvet on an "
 "honest mole. The magic stays in the organs; the animal stays an animal."),
 shared=MOLE + " The leymole's luminous tips and glyph-shimmer are emissive/shimmer treatments over the set (§3e).",
 ramps=[
  ramp3("Fur", "#494356", "#5A5468", "#6C657C"),
  "- Star-nose: flesh `#A87AA8` *(derived)* at the base → **anchor `#C88AD8`** at the luminous tips.",
  "- Glyph shimmer: dim `#6A5AC8` *(derived)* → **anchor `#8A7AE8`** — faint always; the bright end is still a shimmer, never a print.",
 ],
 regions=[
  "**Flanks:** the glyph-shimmer's home — drifting signs in the velvet, densest where charged earth was dug.",
  "**Back:** velvet even, shimmer at the edges of movement.",
  "**Head / star:** the lit organ — feeler tips luminous.",
  "**Forefeet / claws:** faint violet at the claw tips in shimmer light *(derived)*.",
  "**Belly and tail:** plain violet velvet and skin — the current writes on the sides that dig *(derived)*.",
 ],
 life=("The shimmer accumulates with charged digging — a lifetime of current is the coverage "
 "parameter, so age reads as writing density. Star brightness tracks current, not age. No "
 "scars sanctioned beyond claw wear, as the sibling's."),
 shader=("Glyph-shimmer: an animated heat-haze distortion + faint emissive glyph field in the "
 "detail channel — glyphs drift, fade, and never resolve into legible text (a hard must-NOT "
 "with a test: freeze any frame and try to read it; if you can, it failed). Star tips: "
 "emissive, low, violet-pink — diegetic lamps that light the ground at the nose. Velvet: "
 "short-pile sheen as the sibling's. Must NOT: no legible runes, no printed-glyph albedo, no "
 "glow beyond star tips and shimmer, no purple cartoon magic."),
 albedo_from="the shared mole velvet detail set",
 normal="shared mole detail + spade sculpt; glyph field lives in the emissive/detail channel, never the albedo",
 rough="zoned — velvet high-matte, star flesh low (moist), claws mid",
 sss="star-nose feelers (thin flesh, lit from within at the tips)",
 emissive="star tips `#C88AD8` + glyph shimmer `#8A7AE8`, both faint (locked)",
 budget="common mob — 1024 set. The lit star and the shimmer are emissive/shader features and read at 1024 in the dark digs where this animal lives.",
 detail_passes=["star-nose close-up (luminous feeler tips); flank close-up showing glyph-shimmer in the velvet (frames must not resolve to text); spade forefoot close-up."],
 caption=("a mole of soft violet-grey with a star-nose luminous at the tips and faint glyphs "
 "shimmering along its fur like heat-haze made of writing, a blind burrower of deep earth "
 "near rune sites, fur #5A5468, nose #C88AD8, glyph #8A7AE8"),
 forbidden_extra=", legible runes, printed glyphs, visible eyes, black-grey fur, plain pink star",
))

# ---------------- SWAMP PAIR ----------------
CARDS.append(dict(
 file="mob-bog-lurker.md", name="Bog Lurker",
 provenance="original card Oct 2026 (thin format)",
 role="swamp shallows · levels 6–8 · ambusher",
 portrait=("A long crocodilian thing sits in the swamp shallows as a log with eyes — which is "
 "not a metaphor but a job description, held for hours: moss-backed, the long body awash so "
 "only the eyes and nostrils break the waterline, patience like a held breath. The hide is "
 "bog-green over the back, paler at the belly that never shows; the jaws, closed, are a "
 "seam in the log with teeth understating themselves along it. It is the mire toad's hunting "
 "style in a smaller, meaner body: where the toad waits to tongue-strike at range, the "
 "lurker's whole trick is one huge lunge-bite — the log becomes an animal at bite range, "
 "faster than anything that size has a right to be, and after the first bite it is a fair "
 "fight, because the trick is spent and the lurker knows it. Between tricks it returns to "
 "being geography. Swamp birds land on it *(derived)*. That is not whimsy; that is the "
 "certification process, passed daily."),
 silhouette=("A log with eyes: a long, low, moss-backed line at the waterline, two eye bumps "
 "and two nostrils above the surface, everything else awash. Against its swamp sibling: the "
 "mire toad is a squat warty mound with golden eyes and spine mushrooms; the bog lurker is "
 "LONG, crocodilian, and flat — a line, not a mound. At rest on a bog road, the lurker is "
 "the silhouette you don't have: it reads as the scenery's own edge until the lunge files "
 "its objection."),
 never=[
  "A long crocodilian thing on all fours — quadruped, body low and horizontal, head at waterline height; an animal, never a dragon, never a dinosaur pose.",
  "It sits as a log with eyes (locked) — at rest in the shallows, eyes and nostrils above the waterline, the rest awash; the log read is the base state, not a pose option.",
  "Moss-backed (locked) — moss along the back line above the water, never on the belly, never a full coat.",
  "Hide `#4A5A3A`, belly `#8A9A6A` (locked anchors) — bog-green over pale; the belly's paleness is a fact for the lunge frames, since the shallows never show it at rest *(derived)*.",
  "Eyes `#D8A020`, teeth `#D8CFB8` (locked anchors) — golden eyes at the waterline, teeth honest crocodilian.",
  "One huge lunge-bite, then it's a fair fight (locked fight fact) — the first bite is the whole trick, and the build must sell ONE enormous lunge, not a bite combo.",
  "Patience like a held breath (locked) — stillness is the behavior; a fidgeting lurker is a failed render.",
 ],
 not_text=("Not a lurker-person, not a biped — it is an animal, and it is NOT a person / has no -kin "
 "form. Not a dragon and not a dinosaur: an honest crocodilian swamp animal at honest "
 "crocodilian scale. Not the mire toad stretched: no warts-and-mushrooms read, no tongue "
 "weapon — the mouth is the weapon, once. Not a pet log with a comedy read: birds land on it "
 "because it is dangerous and still, in that order."),
 anatomy=("Crocodilian scale *(derived)*: body long — a human's height and a half laid down, "
 "most of it tail *(derived)*; back at rest awash, the body riding at the waterline; out of "
 "water, the belly clears the ground by very little on short legs *(derived)*. Head close-up "
 "layer: a long crocodilian head, flat-skulled; eyes golden, raised on bumps above the "
 "waterline with the nostrils (locked in substance); jaws long, teeth conical and honest, "
 "the overbite's points showing along the seam when closed *(derived)*. Rig notes: "
 "quadruped, low-slung aquatic set: the log state (a true still, breathing at a rate that "
 "doesn't ripple), the lunge (the whole body in one extension), and the fair-fight set "
 "(snaps, tail sweeps at honest speed). The tail is a swimming and lunge rudder — a "
 "multi-segment chain with real mass *(derived rig requirements)*."),
 parts=[
  ("Head", [
   "base colour: hide `#4A5A3A`, skull-top moss-flecked at the waterline *(derived)*",
   "eyes: golden `#D8A020`, raised on bumps above the waterline (locked in substance) — the periscopes of the log",
   "nostrils: raised beside the eyes, above the waterline, valved *(derived)*",
   "teeth: conical, ivory `#D8CFB8`, honest crocodilian set — the points showing along the closed seam *(derived)*",
   "jaws: long, flat, the bite is the whole trick — jaw mass built for ONE huge lunge-bite (locked)",
   "asymmetry: one tooth on the LEFT lower jaw runs longer, breaking the seam line *(derived)*",
   "function: a trap that breathes — eyes and nose above, everything else below, all of it waiting",
  ]),
  ("Body", [
   "base colour: hide anchor `#4A5A3A`, belly anchor `#8A9A6A` (full ramp §3b)",
   "markings: MOSS along the back line (locked) — a living back, green in the seams of the hide; belly pale and never mossed",
   "proportions: LONG — the tail is half the animal; the trunk low and flat, a log's proportions",
   "asymmetry: the moss runs thickest LEFT of the spine, the side that takes the bog road's sun *(derived)*",
   "function: geography with a heartbeat — the body's job is to be mistaken for the swamp's own furniture",
  ]),
  ("Legs", [
   "base colour: hide darkening into the water stain *(derived state)*",
   "proportions: short, splayed, built to hold the body at the waterline and launch the lunge",
   "function: moorings at rest, pistons for exactly one lunge — after that, honest scrambling",
  ]),
  ("Feet", [
   "feet: webbed *(derived — a shallows animal)*, claws dark and digging-worn",
   "function: mud grip and the lunge's push-off",
  ]),
  ("Tail", [
   "base colour: hide-toned, moss flecks along the top ridge *(derived)*",
   "proportions: half the animal's length, muscular, laterally strong",
   "asymmetry: an old bite notch in the RIGHT side of the tail, healed — something once tested the log *(derived)*",
   "function: the lunge's engine and the swim's rudder — the fair fight's sweeps live here too",
  ]),
 ],
 presence=("Habitat: swamp shallows. Behavior (locked): sits as a log with eyes — the mire "
 "toad's hunting style in a smaller, meaner body. Fight (locked): one huge lunge-bite, then "
 "it's a fair fight — the first bite is the whole trick. The encounter, played out *(derived "
 "expansion)*: the skill the lurker teaches is waterline literacy — reading which logs have "
 "eyes, at the cost of the lesson landing once, hard, if you fail the read. Post-lunge, the "
 "fight is honest: snaps and tail sweeps from an animal whose trick is spent and whose "
 "temper is not. Daily pattern *(derived)*: the shallows' warm hours as a log; nights, slow "
 "repositioning to wherever the bog road's traffic will be at dawn. Social: spaced solo "
 "ambushers, as the toad's are — a bog's logs do not cluster *(derived, from the sibling "
 "card's spacing)*. Spawn: rune circle, swamp variant — the circle ripples before the log "
 "does (in-world only). Sound *(derived)*: none at rest; the lunge is water exploding; the "
 "fair fight is splashing and jaw-sound. Drops: lurker skin (waterproof leather), lurker teeth."),
 variants=[
  "**Age — young:** smaller log, moss sparse, lunge shorter — the trick is the same, the geography is less *(derived)*.",
  "**Age — old:** the longest logs in the bog, moss deepest, an eye that has watched roads for years *(derived)*.",
  "**Sex:** no reliable visual read *(derived statement)*.",
  "**Elite:** none named — an old lurker is a slide, not a title *(design statement)*.",
  "**Regional:** this card IS the shallows form; the mire toad is its own card *(cross-card discipline)*.",
  "**State — waterline:** the canonical read is awash (locked); out of water it is the same animal, belly pale and legs short, and slightly less terrifying — a state, not a variant *(derived)*.",
 ],
 scale=("Crocodilian scale *(derived)*: a human's height and a half laid down, half of it tail — "
 "it fights from the waterline, and the part you can see is the smallest part of the argument."),
 bend=("toward the held breath — patience, moss, and one enormous second of violence. The bend "
 "is tempo, not ornament."),
 shared=SWAMP,
 ramps=[
  ramp3("Hide", "#3A4A2E", "#4A5A3A", "#5C6E48"),
  ramp3("Belly", "#76875A", "#8A9A6A", "#9EAD7E"),
  "- Eye: **anchor `#D8A020`** (golden), constant.",
  "- Teeth: shaded `#C9BCA2` *(derived)* → **anchor `#D8CFB8`** → worn bright `#E8E1CE` *(derived)*.",
 ],
 regions=[
  "**Back:** moss-backed (locked) — moss in the hide's seams along the spine line.",
  "**Flanks:** bog-green, water-stained low (state).",
  "**Belly:** the pale zone — shown only in lunge frames and out of water.",
  "**Head:** flat skull, eye/nostril bumps, moss flecks at the waterline.",
  "**Legs and feet:** short, dark-stained, webbed.",
  "**Tail:** hide-toned, moss flecks on the top ridge.",
 ],
 life=("Moss coverage grows with stillness and age — the best logs are the oldest (coverage "
 "parameter). The tail notch and jaw wear are the damage archive at low weight *(derived)*. "
 "State: waterline height is habitat-driven; wetness is the animal's whole medium, so the "
 "wetness response is its resting state, not an event."),
 shader=("Hide: wet specular as the resting state — the lurker is a wet animal; roughness "
 "drops at the waterline zone. Moss: soft scattering, brightens when wet. Eyes: golden "
 "catchlight above the water — the periscope read. Belly (in lunge frames): paler, wetter "
 "sheen. No emissive (none locked). Must NOT: no dry matte hide at rest, no dragon gloss, no "
 "cartoon log-brown — the hide is GREEN."),
 albedo_from="the shared swamp hide detail set",
 normal="shared swamp detail + hide scute sculpt along the back",
 rough="zoned — hide mid-low (wet), moss mid, belly low (wettest), teeth mid",
 sss="none — no thin parts read above the waterline except the eye bumps' skin, folded into the detail set *(derived ruling)*",
 emissive="none — this card locks no glow",
 budget="common mob — 1024 set. The log read is silhouette and waterline discipline; the eyes and the moss back must survive at 1024.",
 detail_passes=["head close-up at the waterline (eye and nostril bumps, tooth seam); moss-back close-up; lunge study pass (belly pale, jaws at full extension)."],
 caption=("a long crocodilian thing sitting in swamp shallows as a log with eyes, moss-backed, "
 "eyes and nostrils above the waterline, patience like a held breath, hide #4A5A3A, belly "
 "#8A9A6A, eye #D8A020, teeth #D8CFB8"),
 forbidden_extra=", dragon features, dinosaur posture, tongue weapon, mushrooms on the back",
))

CARDS.append(dict(
 file="mob-mire-toad.md", name="Mire Toad",
 provenance="card drafted from Cory's Gemini art, Oct 11 2026. Name provisional — Cory's call; original card's Gemini-approved set carried below unchanged",
 role="swamp ambush mob — teaches watching the water (swamps, shallows, bog roads)",
 portrait=("An enormous swamp toad sits in the shallows being a rock — moss-green, warty, "
 "motionless, with blue mushrooms sprouting along its spine that glow faintly in the swamp "
 "dark, and the rock is a lie the toad tells with its whole body. The eyes are huge and "
 "golden, domed on top of the head, and they are the only part that admits to being alive. "
 "The mouth is a cavern: purple inside, and folded in it a tongue that unrolls like a whip — "
 "longer than the toad looks, purple, prehensile, curling at the tip when it lands (art-"
 "locked). It sits motionless until the throat inflates — visible, audible, a croak building "
 "like a drawn bow — and then the tongue strikes at range and the rock is a toad again, "
 "pulling something back to the cavern. It is the swamp's lesson in watching the water, "
 "taught by the water's most patient landlord. The bog lurker learned its trade from this "
 "animal and made it meaner; the toad remains the original: bigger, older, and in no hurry "
 "whatsoever, because the bog brings dinner to the rocks that wait."),
 silhouette=("A warty mound in the shallows: squat, wide, domed — a rock's outline with two "
 "golden eye-domes on top and a faint blue mushroom line along the back that glows in the "
 "dark. Against its swamp sibling: the mire toad is a MOUND where the bog lurker is a LINE; "
 "golden domed eyes and spine mushrooms here, waterline periscopes and moss there. At rest "
 "in swamp dark the mushrooms are the tell — a small blue constellation that experienced "
 "players do not step toward."),
 never=[
  "An enormous swamp toad on all fours — quadruped, squat, body low and horizontal, head at the front at animal height (locked rig in substance).",
  "Moss-green warty hide `#5A7A3A` (locked palette, MIRE) — warts are the texture, never smooth frog skin.",
  "Huge golden eyes `#D8A020` (locked) — domed, on top of the head, the ambush read.",
  "Cavernous purple mouth `#6A3A6A` (locked) with a tongue that unrolls like a whip (locked signature) — purple, prehensile, longer than the toad looks, curling at the tip (art-locked).",
  "Blue mushrooms sprout along its spine `#4AA8C8` (locked) — densest at the shoulders, thinning toward the hips (art-locked), glowing faintly blue in the swamp dark (locked VFX).",
  "Sits motionless in the shallows (locked) — the card must read 'rock that is actually a toad' at rest (locked signature).",
  "Attack telegraph (locked): throat inflates (visible + audible croak) — then the tongue strikes at range.",
  "Belly `#8A9A6A` (locked anchor) — the pale underside of the rock, seen when it rears for the strike *(derived placement)*.",
 ],
 not_text=("Not a toad-person, not a biped — it is an animal, and it is NOT a person / has no -kin "
 "form. Not a frog prince, not a cartoon swamp mascot: the golden eyes are a predator's "
 "rangefinder, not a smile. Not the bog lurker: no lunge-bite design, no crocodilian line — "
 "this is a squat artillery piece that fires its tongue. Not a mushroom creature: the "
 "mushrooms grow ON a toad; the toad is the animal, the blue is its garden."),
 anatomy=("Enormous, squat *(locked in substance)*: back at roughly a standing human's knee-to-"
 "mid-thigh height *(derived)*; body a wide dome — width near its length, a rock's proportions "
 "*(derived)*; mass low and spread. Head close-up layer: the head is mostly mouth and eyes — "
 "eyes huge, golden, domed above the skull line; mouth a wide seam that opens into the purple "
 "cavern; the tongue folds inside at rest and unrolls past the body's front edge at strike "
 "(art-locked length). Rig notes (locked in substance): quadruped, squat; special — the "
 "tongue is a separate articulated appendage. The throat sac is a rig/blend requirement for "
 "the inflation telegraph *(derived from the locked telegraph)*; mushrooms are spine "
 "geometry, densest at the shoulders (art-locked distribution)."),
 parts=[
  ("Head", [
   "base colour: moss-green warty hide `#5A7A3A`, wart crowns paler *(derived)*",
   "eyes: HUGE, golden `#D8A020` (locked) — domed on top of the head, wet, unblinking longer than comfort allows *(derived)*",
   "mouth: CAVERNOUS, purple `#6A3A6A` inside (locked) — the seam at rest, the cavern at strike",
   "tongue: purple (locked palette family) — prehensile, longer than the toad looks, unrolls like a whip, curls at the tip (art-locked); a separate articulated appendage (locked rig)",
   "throat: inflates for the telegraph (locked) — visible swell + audible croak before the strike",
   "asymmetry: the LEFT eye dome sits a fraction higher than the right *(derived)*",
   "function: a rangefinder over a cavern — the eyes judge the range, the throat announces the shot, the tongue takes it",
  ]),
  ("Body", [
   "base colour: hide anchor `#5A7A3A`, belly anchor `#8A9A6A` (locked palette)",
   "markings: WARTS across the whole back and flanks (locked texture); blue MUSHROOMS along the spine `#4AA8C8` (locked), densest at the shoulders, thinning toward the hips (art-locked)",
   "proportions: a squat dome — the rock read; width rivals length",
   "asymmetry: the mushroom cluster's largest cap stands LEFT of the spine at the shoulders *(derived)*",
   "function: a rock that is actually a toad (locked read) — the body's job is geology, until the throat moves",
  ]),
  ("Legs", [
   "base colour: hide-toned, warty above, smoother in the folds *(derived)*",
   "proportions: hind legs folded mountains at the dome's sides; forelegs short props",
   "function: mostly anchors — this animal's range is its tongue; the legs reposition the rock between meals",
  ]),
  ("Feet", [
   "feet: webbed, splayed, mud-caked *(derived)*",
   "function: shallows grip — the rock does not drift",
  ]),
  ("Tail", [
   "base colour: none — a toad's tail is absent by anatomy *(design statement)*",
   "function: the card states it plainly: no tail; the silhouette's rear is the dome and the folded hind legs",
  ]),
  ("Spine Mushrooms", [
   "base colour: blue anchor `#4AA8C8` (locked) — caps blue, stems pale *(derived)*",
   "surface: caps smooth, faintly GLOWING in the swamp dark (locked VFX) — a faint blue, diegetic, never a lantern",
   "placement: along the spine (locked), densest at the shoulders, thinning toward the hips (art-locked)",
   "asymmetry: largest cap left of the spine (see Body)",
   "function: the garden the rock keeps — alchemy on the hoof, and the dark-water tell that teaches players to watch",
  ]),
 ],
 presence=("Habitat (locked): swamps, shallows, bog roads. Pack/solo (locked): solo ambushers, "
 "spaced apart. Attack telegraph (locked): throat inflates (visible + audible croak) — then "
 "the tongue strikes at range. The lesson (locked role): teaches watching the water. The "
 "fight, played out *(derived expansion)*: range is the argument — inside tongue range, the "
 "toad is artillery with a reload you can hear building; the skilled fight is range "
 "discipline and using the inflation window to move, because the tongue, once unrolled, "
 "commits to its line. The bog lurker fights the same water the opposite way (one lunge, "
 "then honest), and the pair of cards together are the swamp's whole curriculum. Daily "
 "pattern *(derived)*: the shallows' warm hours as a rock; repositioning at night to "
 "tomorrow's rock. Spawn: rune circle, swamp variant (in-world only — never in modeling "
 "shots). Sound: the building croak; otherwise the swamp's own noise, minus the frogs near "
 "this rock *(derived)*. Loot hook (locked): tongue (crafting — whip component?), mushrooms "
 "(alchemy)."),
 variants=[
  "**Age — young:** smaller rock, mushrooms few, tongue shorter — the garden and the artillery grow together *(derived)*.",
  "**Age — old:** the biggest rocks in the bog, mushroom clusters fullest, warts deepest *(derived)*.",
  "**Sex:** no reliable visual read *(derived statement)*.",
  "**Elite:** none named — an old toad on a bog road is the slide's top *(design statement)*.",
  "**Regional:** this card IS the swamp form; the bog lurker is its own card *(cross-card discipline)*.",
  "**Seasonal/state:** mushroom glow brightens in the wet season's dark (a state parameter on the locked glow); the toad itself does not change *(derived)*.",
 ],
 scale=("Enormous for a toad *(locked in substance)*: back at roughly a standing human's "
 "knee-to-mid-thigh height *(derived)*, a dome a grown person could sit on — briefly, and at "
 "the tongue's discretion."),
 bend=("toward the primeval swamp — warts, cavern mouth, and a glowing garden on an honest "
 "toad. The bend is age and patience, not fantasy anatomy."),
 shared=SWAMP,
 ramps=[
  ramp3("Hide (moss)", "#48622E", "#5A7A3A", "#6E9248"),
  ramp3("Belly", "#76875A", "#8A9A6A", "#9EAD7E"),
  "- Eye: **anchor `#D8A020`** (golden), constant — wet specular, no emissive.",
  ramp3("Mouth / tongue (purple)", "#552A55", "#6A3A6A", "#7E4A7E"),
  "- Mushroom: dim `#35809E` *(derived)* → **anchor `#4AA8C8`** — the glow lives at the anchor and below; never brighter (locked: FAINTLY).",
 ],
 regions=[
  "**Back:** wartiest hide, mushroom line along the spine — the garden's ground.",
  "**Flanks:** warts thinning down toward the waterline.",
  "**Belly:** the pale zone — the rock's underside.",
  "**Head:** eyes domed and golden; mouth seam across the whole front; throat sac below.",
  "**Legs:** folded, warty above, smooth in the folds.",
  "**Feet:** webbed, mud as a state.",
 ],
 life=("Warts deepen and mushrooms spread with age — coverage parameters, the garden keeping "
 "the years. Tongue length is adult-fixed *(derived)*. State: throat inflation is a fight "
 "state; mushroom glow tracks wet-season dark (see Variants). No scars sanctioned — things "
 "that bite this rock are in the tongue's archive, not on its hide *(derived)*."),
 shader=("Mushrooms: faint blue emissive (locked glow) — diegetic, low, the swamp dark's "
 "read. Eyes: wet specular, strong catchlight, no emissive. Mouth/tongue: wet low roughness, "
 "purple saturation held in the locked range — the cavern reads wet, not glossy-plastic. "
 "Hide: wet sheen as the swamp resting state (shared with the lurker, §3 swamp discipline); "
 "warts carry the detail channel. Throat sac: stretches with the inflation — roughness "
 "thins as it swells *(derived)*. Must NOT: no bright lantern mushrooms, no cartoon frog "
 "gloss, no glow anywhere but the mushroom caps."),
 albedo_from="the shared swamp hide detail set",
 normal="shared swamp detail + wart sculpt; mushroom caps are geometry with their own material",
 rough="zoned — hide mid (wet), warts mid-high, mouth/tongue low (wet), mushroom caps mid",
 sss="throat sac when inflated (thin stretched skin) *(derived)*",
 emissive="mushroom caps only, faint blue `#4AA8C8` (locked glow)",
 budget="common mob — 1024 set. The mushroom line and the golden eyes must read at 1024 in swamp dark; both are emissive/specular features, so they will.",
 detail_passes=["open-mouth close-up with the purple tongue fully unrolled (signature, from the original card); golden eye close-up; spine mushroom cluster close-up. Base pass stays mouth-closed, tongue folded (original card)."],
 caption=("an enormous swamp toad with moss-green warty hide, huge golden eyes, a cavernous "
 "purple mouth, a tongue that unrolls like a whip, and blue mushrooms sprouting along its "
 "spine, sitting motionless in the shallows, hide #5A7A3A, belly #8A9A6A, golden eyes "
 "#D8A020, mouth purple #6A3A6A, mushroom blue #4AA8C8"),
 forbidden_extra=", tongue out in the base pass, leaping, bright lantern mushrooms, smooth frog skin",
 art=("## Approved reference art (carried from the original card)\n\n"
 "Reference files (in `art/gemini-approved/`):\n"
 "- `swamp-toad.jpg` — studio render: giant toad, long purple tongue out, blue mushrooms along the back. (Filed under the set's \"swamp toad\" name; matches this card's locked description — purple mouth/tongue, spine mushrooms, golden eyes.)\n"
 "- `swamp-toad-illustrated.jpg` — illustrated-style variant in swamp scenery.\n\n"
 "New details the art adds:\n"
 "- Tongue unrolls well past the body's front edge and curls at the tip — whip length confirmed on-model.\n"
 "- Mushroom caps cluster densest at the shoulders and thin toward the hips."),
))

if __name__ == "__main__":
    for c in CARDS:
        build(c)
    print("total:", len(CARDS))
