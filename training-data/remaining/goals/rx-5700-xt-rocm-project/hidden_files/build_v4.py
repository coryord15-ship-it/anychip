import re
from pathlib import Path

src = Path.home() / "workspace/joe-link/syophyte-scaler-v3.py"
dst = Path.home() / "workspace/joe-link/syophyte-scaler-v4.py"
text = src.read_text(encoding="utf-8")

def rep(old, new, count=1):
    global text
    assert text.count(old) >= 1, "NOT FOUND: %r" % old[:120]
    text = text.replace(old, new, count)

# ---- 1. replace the whole parent header (up to first import) ----
idx = text.index("import hashlib")
header = '''# syophyte-scaler-v4.py
#
# Joe Link job: RX 5700 XT (gfx1010 / RDNA1) rolling
# queue, SPEED SET item S4d -- SYOPHYTE SCALER v4.
# SYNTHETIC HARNESS ONLY (same ruling as S4: no
# game host, no interactive host; procedural
# frames, analytic ground truth, headless).
#
# WHY v4 EXISTS -- v3's NARROW 540p PSNR LOSS
# (item S4c, job 20261209-162623-syophyte-scaler-v3):
# v3 implemented EASU with the EXACT published
# FSR1 constants, yet its full pipeline at RCAS
# sharpness 0.5 still LOST 540p PSNR narrowly
# (25.15 vs bilinear 25.29 dB) while WINNING
# 540p SSIM (0.9441 vs 0.9166) and winning BOTH
# metrics at 720p (29.69 vs 28.41 dB, SSIM
# 0.9605 vs 0.9287). v3's own evidence routes
# at 540p scored PSNR: EASU-only 25.21,
# sharpness-0.25 25.23 -- monotonically better
# as sharpening decreases, but still below
# bilinear. The EASU and RCAS kernel math is
# therefore NOT touched in v4 (including the
# disclosed APrxLo deviation note carried in
# the kernel source: the published code's
# low-precision bit-trick reciprocals are
# evaluated exactly; every mapping constant,
# polynomial coefficient and clamp is the
# published value).
#
# THE ONE CHANGE IN v4 -- PER-SCALE
# CONFIGURATION SELECTION. Candidate
# configurations, ALL measured in-job at both
# scales and both frames:
#   (a) EASU + RCAS sharpness 0.5
#   (b) EASU + RCAS sharpness 0.25
#   (c) EASU-only (RCAS off)
#   (d) EASU + RCAS sharpness 0.125
# FIXED PREFERENCE ORDER, STATED HERE BEFORE
# ANY RUN (prefer more sharpening):
#   sharpness 0.5, then sharpness 0.25, then
#   sharpness 0.125, then EASU-only.
# For EACH scale independently, the ship
# candidate is the FIRST configuration in
# that fixed order that beats bilinear on
# BOTH PSNR and SSIM at that scale on BOTH
# frames. The bars do NOT move; selection is
# over configurations only, and every
# candidate's numbers are recorded in
# RESULT_JSON (quality[] routes + selection).
# The shipped module (v4-distinct names
# gfx1010_syophyte_v4.py / gfx1010_syophyte_v4.dll,
# ABI 4) encodes the per-scale winning
# configuration as a scale->sharpness table
# keyed by OUTPUT resolution, applied by the
# module's upscale() when no explicit
# sharpness is passed; if the two scales pick
# different configurations, the module ships
# both. If NO configuration clears a scale,
# nothing ships and the verdict names the
# best-measured configuration per scale and
# its remaining gap. Timing completeness
# still gates the ship: the WINNING
# configuration is timed per scale and
# candidate timings are recorded for ALL
# configurations. A catalog candidate is
# emitted ONLY on ship.
#
# CARRIED ORIGINALS (context only, never fed
# to selection): v1, v2 and v3 numbers are
# carried in every record as v1_originals /
# v2_originals / v3_originals.
#
# HARNESS: identical to v3/v2/S4 -- same
# analytic procedural scene (scene code
# byte-identical, so numbers are comparable),
# same scales (960x540->1920x1080, 1280x720->
# 2560x1440), same metrics (PSNR + 8x8
# block-SSIM + gradient error + MAE, frames
# t=0/t=1), same routes R0 bilinear / R1
# bicubic floors, R3 conditional FSR probe
# (evidence only, never faked). HIP-event
# timing: warmup 5, median of 15.
#
# BARS (unchanged): "beats bilinear" = beat
# R0 on BOTH PSNR and SSIM at the same scale,
# both frames. Ship gate: a selected
# configuration at BOTH scales AND timing
# completeness (a deadline-truncated timing
# stage = honest FAIL, no ship).
#
# House rules (same as S4): device verified
# by NAME (contains 5700 XT) AND arch
# (gcnArchName gfx1010, accepting the
# gfx1010:<features> suffix) in child AND
# shipped module before measuring; LM Studio
# gate fail-closed (exact HTTP 200 required);
# environment header + GPU clock/power at
# start and end (explicit unavailable strings,
# never a bare None); PROGRESS lines
# (label/done/total/value); RESULT_JSON on
# every exit path; hipcc toolchain stage;
# ship discipline = in-venv commonpath + no
# different-content overwrite + post-copy
# SHA-256 + SHA-gated rollback; children ONLY
# via subprocess.run only;
# timeouts well under the 7200 s agent cap
# (child 5400 s, soft deadline 4800 s, compile
# 900 s); stdlib-only parent; ASCII only.
'''
text = header + text[idx:]

# ---- 2. global identifier renames ----
for old, new in [
    ("syophyte-scaler-v3", "syophyte-scaler-v4"),
    ("syophyte_v3", "syophyte_v4"),
    ("SyophyteV3", "SyophyteV4"),
    ("S4c", "S4d"),
    ("run-syophyte-v3-", "run-syophyte-v4-"),
    ("syophyte-v3-results", "syophyte-v4-results"),
    ("Syophyte Scaler v3", "Syophyte Scaler v4"),
    ("SYOPHYTE SCALER v3", "SYOPHYTE SCALER v4"),
]:
    text = text.replace(old, new)
# bare v3 prose -> v4 (historical v1/v2 strings contain no "v3")
text = text.replace("v3", "v4")
text = text.replace("V3", "V4")
# ABI 3 -> 4
rep("return 3;", "return 4;")
rep("_ABI_EXPECTED = 3", "_ABI_EXPECTED = 4")
# v2 originals note: after rename it says job ...-v2 (unchanged, good)

# ---- 3. shipped module: per-scale config table + resolution ----
rep('''_ABI_EXPECTED = 4
''', '''_ABI_EXPECTED = 4

# Per-scale winning configuration, keyed by
# OUTPUT resolution (width, height); the value
# is the RCAS sharpness for that scale, or None
# for EASU-only (RCAS off). This table is the
# v4 harness's PLACEHOLDER (the v3 default,
# sharpness 0.5 at both scales): when the v4
# job ships, its child REWRITES this exact
# line with the per-scale configurations its
# in-job selection measured and selected, so
# the shipped module encodes the winners. An
# explicit sharpness argument to upscale()
# always overrides this table.
_SCALE_CONFIG = {(1920, 1080): 0.5, (2560, 1440): 0.5}
''')
rep("    def upscale(self, img, scale=2.0, sharpness=0.5):",
    "    def upscale(self, img, scale=2.0, sharpness=None):")
rep('''        ow, oh = int(owf), int(ohf)
        dev = torch.device("cuda", self.device_index)''',
    '''        ow, oh = int(owf), int(ohf)
        if sharpness is None:
            # v4 per-scale selection: the winning
            # configuration for this OUTPUT
            # resolution (None = EASU-only).
            sharpness = _SCALE_CONFIG.get(
                (ow, oh), 0.5)
        dev = torch.device("cuda", self.device_index)''')
rep('''        self._launch(img, mid, iw, ih, ow, oh, 0,
                     float(scale), stream)
        self._launch(mid, out, ow, oh, ow, oh, 1,
                     float(sharpness), stream)
        return out''',
    '''        self._launch(img, mid, iw, ih, ow, oh, 0,
                     float(scale), stream)
        if sharpness is None:
            return mid
        self._launch(mid, out, ow, oh, ow, oh, 1,
                     float(sharpness), stream)
        return out''')

# ---- 4. child: configs + v3 originals ----
rep('''             "and indicting the v2 EASU stage")}''',
    '''             "and indicting the v2 EASU stage")}

V3_ORIGINALS = {
    "540p-to-1080p": {
        "syophyte_psnr_db": 25.15,
        "syophyte_ssim": 0.9441,
        "bilinear_psnr_db": 25.29,
        "bilinear_ssim": 0.9166,
        "easu_only_psnr_db": 25.21,
        "syophyte_s025_psnr_db": 25.23},
    "720p-to-1440p": {
        "syophyte_psnr_db": 29.69,
        "syophyte_ssim": 0.9605,
        "bilinear_psnr_db": 28.41,
        "bilinear_ssim": 0.9287},
    "note": ("v3 (item S4c, job "
             "20261209-162623-syophyte-scaler-v3) "
             "measured numbers, carried as "
             "ORIGINALS for comparison only; "
             "never fed to v4 selection: v3 with "
             "exact published FSR1 EASU constants "
             "lost 540p PSNR narrowly at "
             "sharpness 0.5 (25.15 vs bilinear "
             "25.29 dB) while winning SSIM and "
             "winning both metrics at 720p; its "
             "540p evidence routes scored PSNR "
             "EASU-only 25.21 and sharpness-0.25 "
             "25.23, monotonically better as "
             "sharpening decreases")}

# v4 candidate configurations, in the FIXED
# preference order stated in the parent header
# BEFORE any run (prefer more sharpening):
# s050, then s025, then s0125, then EASU-only.
# Route keys match the quality[] route names
# (suffix "/f<frame>" is appended per frame).
CONFIGS = [
    ("s050", "syophyte", 0.5),
    ("s025", "syophyte_s025", 0.25),
    ("s0125", "syophyte_s0125", 0.125),
    ("easu_only", "syophyte_easu_only", None),
]
PREFERENCE_ORDER = [c[0] for c in CONFIGS]
TIMING_ROUTES = ["bilinear", "bicubic", "syophyte",
                 "syophyte_s025", "syophyte_s0125",
                 "syophyte_easu_only"]''')

# child state: carry v3 originals + selection
rep('''             "v1_originals": V1_ORIGINALS,
             "v2_originals": V2_ORIGINALS}''',
    '''             "v1_originals": V1_ORIGINALS,
             "v2_originals": V2_ORIGINALS,
             "v3_originals": V3_ORIGINALS,
             "selection": {}}''')

# ---- 5. child stage 2: extra candidate route + selection ----
rep('''        if route == "syophyte":
            return scaler.upscale(
                low_t, scale=SCALE_FACTOR,
                sharpness=SHARPNESS)
        raise ValueError("unknown route %s" % route)''',
    '''        if route == "syophyte":
            return scaler.upscale(
                low_t, scale=SCALE_FACTOR,
                sharpness=SHARPNESS)
        if route == "syophyte_s025":
            return scaler.upscale(
                low_t, scale=SCALE_FACTOR,
                sharpness=0.25)
        if route == "syophyte_s0125":
            return scaler.upscale(
                low_t, scale=SCALE_FACTOR,
                sharpness=0.125)
        if route == "syophyte_easu_only":
            return scaler.upscale_easu_only(
                low_t, scale=SCALE_FACTOR)
        raise ValueError("unknown route %s" % route)''')

# s0125 evidence block, mirroring the s025 block
rep('''            prev_gt = gt
            save()''',
    '''            # v4 NEW candidate (in the selection
            # set): full pipeline at RCAS
            # sharpness 0.125, scored identically.
            s125_t = scaler.upscale(
                low_t, scale=SCALE_FACTOR,
                sharpness=0.125)
            torch.cuda.synchronize()
            s125 = s125_t.float().cpu().numpy()
            q_s125 = quality(np, s125, gt)
            per_route["syophyte_s0125/f%d" % frame] = q_s125
            log("  %s frame %d route "
                "syophyte_s0125: PSNR %.3f dB, "
                "SSIM %.5f, grad-err %.5f, "
                "MAE %.5f"
                % (label, frame, q_s125["psnr_db"],
                   q_s125["ssim"],
                   q_s125["gradient_error"],
                   q_s125["mae"]))
            prev_gt = gt
            save()''')

# selection logic: replace the v3 win-check block
rep('''        # Win check on frame 0 (the still) AND
        # frame 1: both frames must beat bilinear
        # on both metrics for the scale to count.
        scale_ok = True
        for frame in FRAMES:
            b = per_route["bilinear/f%d" % frame]
            s = per_route["syophyte/f%d" % frame]
            if not (s["psnr_db"] > b["psnr_db"]
                    and s["ssim"] > b["ssim"]):
                scale_ok = False
        quality_pass_by_scale[label] = scale_ok
        state["quality"].append({
            "scale": label, "in": [iw, ih],
            "out": [ow, oh], "factor": SCALE_FACTOR,
            "sharpness": SHARPNESS,
            "v1_originals": V1_ORIGINALS.get(label),
            "v2_originals": V2_ORIGINALS.get(label),
            "routes": per_route,
            "syophyte_beats_bilinear_both_metrics":
                scale_ok})
        log("  %s: syophyte beats bilinear on both "
            "metrics (both frames): %s"
            % (label, scale_ok))
        save()''',
    '''        # v4 PER-SCALE CONFIGURATION SELECTION
        # (the selection logic lives here, in
        # stage 2 of the child, immediately after
        # every candidate is scored): for THIS
        # scale, walk CONFIGS in the FIXED
        # preference order stated in the parent
        # header (s050, s025, s0125, easu_only)
        # and select the FIRST configuration that
        # beats bilinear on BOTH PSNR and SSIM on
        # BOTH frames. The bars do not move.
        cand_rec = {}
        for (cname, rkey, csharp) in CONFIGS:
            beats = True
            ap = 0.0
            as_ = 0.0
            for frame in FRAMES:
                b = per_route["bilinear/f%d" % frame]
                s = per_route["%s/f%d" % (rkey, frame)]
                ap += s["psnr_db"]
                as_ += s["ssim"]
                if not (s["psnr_db"] > b["psnr_db"]
                        and s["ssim"] > b["ssim"]):
                    beats = False
            cand_rec[cname] = {
                "route": rkey, "sharpness": csharp,
                "beats_bilinear_both_metrics_both_frames":
                    beats,
                "avg_psnr_db": ap / len(FRAMES),
                "avg_ssim": as_ / len(FRAMES)}
        b_ap = sum(per_route["bilinear/f%d" % f]
                   ["psnr_db"] for f in FRAMES) / len(FRAMES)
        b_as = sum(per_route["bilinear/f%d" % f]
                   ["ssim"] for f in FRAMES) / len(FRAMES)
        selected = None
        for cname in PREFERENCE_ORDER:
            if cand_rec[cname][
                    "beats_bilinear_both_metrics_both_frames"]:
                selected = cname
                break
        best_name = None
        for cname in PREFERENCE_ORDER:
            if best_name is None or cand_rec[cname][
                    "avg_psnr_db"] > cand_rec[best_name][
                    "avg_psnr_db"]:
                best_name = cname
        sel_rec = {
            "preference_order": list(PREFERENCE_ORDER),
            "candidates": cand_rec,
            "selected_config": selected,
            "selected_sharpness": (
                cand_rec[selected]["sharpness"]
                if selected else None),
            "bilinear_avg_psnr_db": b_ap,
            "bilinear_avg_ssim": b_as,
            "best_measured_config": best_name,
            "best_avg_psnr_db":
                cand_rec[best_name]["avg_psnr_db"],
            "best_avg_ssim":
                cand_rec[best_name]["avg_ssim"],
            "best_psnr_gap_db":
                b_ap - cand_rec[best_name]["avg_psnr_db"],
            "best_ssim_gap":
                b_as - cand_rec[best_name]["avg_ssim"]}
        selections[label] = sel_rec
        state["selection"] = selections
        scale_ok = selected is not None
        quality_pass_by_scale[label] = scale_ok
        state["quality"].append({
            "scale": label, "in": [iw, ih],
            "out": [ow, oh], "factor": SCALE_FACTOR,
            "sharpness": SHARPNESS,
            "v1_originals": V1_ORIGINALS.get(label),
            "v2_originals": V2_ORIGINALS.get(label),
            "v3_originals": V3_ORIGINALS.get(label),
            "selection": sel_rec,
            "routes": per_route,
            "syophyte_beats_bilinear_both_metrics":
                scale_ok})
        log("  %s: v4 selection: %s (sharpness %s); "
            "best-measured %s, PSNR gap %.3f dB, "
            "SSIM gap %.5f"
            % (label, selected,
               sel_rec["selected_sharpness"], best_name,
               sel_rec["best_psnr_gap_db"],
               sel_rec["best_ssim_gap"]))
        save()''')
rep('''    routes = ["bilinear", "bicubic", "syophyte"]
    quality_pass_by_scale = {}''',
    '''    routes = ["bilinear", "bicubic", "syophyte"]
    selections = {}
    quality_pass_by_scale = {}''')
rep('''        "bars": ("syophyte PSNR and SSIM both "
                 "greater than bilinear, both "
                 "frames, both scales (ship gate); "
                 "per-scale wins reported in "
                 "quality[]")}''',
    '''        "bars": ("per scale, the FIRST "
                 "configuration in the fixed "
                 "preference order (s050, s025, "
                 "s0125, easu_only) whose PSNR and "
                 "SSIM both exceed bilinear on both "
                 "frames is selected; ship requires "
                 "a selection at BOTH scales; "
                 "per-scale selection reported in "
                 "selection{} and quality[]")}''')

# ---- 6. child stage 3: time every candidate ----
text = text.replace('len(SCALES) * len(routes)',
                    'len(SCALES) * len(TIMING_ROUTES)')
rep('''        for route in routes:
            if deadline_hit():
                log("  timing stopped mid-scale: "
                    "soft deadline")''',
    '''        for route in TIMING_ROUTES:
            if deadline_hit():
                log("  timing stopped mid-scale: "
                    "soft deadline")''')
rep('''            rec = {"scale": label, "route": route,''',
    '''            win_route = None
            _sel = selections.get(label, {})
            if _sel.get("selected_config"):
                win_route = dict(
                    (c[0], c[1]) for c in CONFIGS)[
                    _sel["selected_config"]]
            rec = {"scale": label, "route": route,
                   "is_winning_config":
                       route == win_route,''')

# ---- 7. child stage 4: patch module table on ship ----
rep('''    else:
        ship["attempted"] = True
        copied = []''',
    '''    else:
        # Encode the per-scale winners into the
        # module BEFORE copying: rewrite its
        # _SCALE_CONFIG line with the selected
        # scale->sharpness table (None = EASU-only
        # for that scale), then refresh the
        # recorded module hash so the post-copy
        # SHA checks cover the patched bytes.
        try:
            _tbl = {}
            for (_lab, _iw, _ih, _ow, _oh) in SCALES:
                _tbl[(_ow, _oh)] = selections[
                    _lab]["selected_sharpness"]
            _line = "_SCALE_CONFIG = {%s}" % ", ".join(
                "(%d, %d): %s" % (k[0], k[1],
                                  repr(v))
                for k, v in sorted(_tbl.items()))
            _mtxt = module_path.read_text(
                encoding="utf-8")
            _new, _n = re.subn(
                r"_SCALE_CONFIG = \\{.*\\}",
                _line, _mtxt, count=1)
            if _n != 1:
                raise RuntimeError(
                    "_SCALE_CONFIG line not found in "
                    "module text")
            module_path.write_text(_new,
                                   encoding="utf-8")
            state["module_file"] = {
                "path": str(module_path),
                "size": module_path.stat().st_size,
                "sha256": sha256_file(module_path)}
            ship["scale_config"] = {
                "%dx%d" % k: v for k, v in _tbl.items()}
            log("  ship: module _SCALE_CONFIG "
                "rewritten to %s" % _line)
            save()
        except Exception as e:
            ship["reason"] = (
                "module scale-config rewrite failed: "
                "%r; nothing ships" % (e,))
            state["ship"] = ship
            save()
            log("  ship: attempted=False shipped=False "
                "reason=%s" % ship["reason"])
            progress(7, 8, "catalog-entry-done")
            log("RESULT: ship blocked before copy")
            return 0
        ship["attempted"] = True
        copied = []''')
# child needs re for the subn call
rep('''import hashlib
import importlib.util
import json''',
    '''import hashlib
import importlib.util
import json
import re''')

# ---- 8. catalog candidate ONLY on ship ----
rep('''    if quality_pass:
        state["catalog_candidate"] = {''',
    '''    if quality_pass and ship["shipped"]:
        state["catalog_candidate"] = {''')
rep('''            "sharpness": SHARPNESS,
            "sharpness_gain": SHARPNESS * 2.0,''',
    '''            "selection": state.get("selection"),
            "scale_config": ship.get("scale_config"),
            "sharpness": ("per-scale, see "
                          "scale_config"),
            "sharpness_gain": ("per-scale: "
                               "sharpness * 2"),''')

# ---- 9. verdicts ----
rep('''    if quality_pass and timing_complete:
        bits = []
        for qrec in state["quality"]:
            s0 = qrec["routes"]["syophyte/f0"]
            b0 = qrec["routes"]["bilinear/f0"]
            bits.append(
                "%s syophyte PSNR %.2f vs bilinear "
                "%.2f dB, SSIM %.4f vs %.4f"
                % (qrec["scale"], s0["psnr_db"],
                   b0["psnr_db"], s0["ssim"],
                   b0["ssim"]))
        tbits = ["%s %s %.2f ms"
                 % (t["scale"], t["route"],
                    t["ms_per_frame"])
                 for t in state["timing"]]
        state["verdict"] = (
            "PASS: Syophyte Scaler v4 beats bilinear "
            "on BOTH PSNR and SSIM at both scales "
            "on gfx1010 (%s). Timing (complete): %s. "
            "Ship: %s"
            % ("; ".join(bits), "; ".join(tbits),
               ship["reason"]))''',
    '''    if quality_pass and timing_complete:
        bits = []
        for qrec in state["quality"]:
            sel = qrec["selection"]
            rkey = dict((c[0], c[1]) for c in CONFIGS)[
                sel["selected_config"]]
            s0 = qrec["routes"]["%s/f0" % rkey]
            b0 = qrec["routes"]["bilinear/f0"]
            bits.append(
                "%s selected %s (sharpness %s): PSNR "
                "%.2f vs bilinear %.2f dB, SSIM %.4f "
                "vs %.4f"
                % (qrec["scale"], sel["selected_config"],
                   sel["selected_sharpness"],
                   s0["psnr_db"], b0["psnr_db"],
                   s0["ssim"], b0["ssim"]))
        tbits = ["%s %s %.2f ms"
                 % (t["scale"], t["route"],
                    t["ms_per_frame"])
                 for t in state["timing"]
                 if t["route"] not in ("bilinear",
                                       "bicubic")]
        state["verdict"] = (
            "PASS: Syophyte Scaler v4 per-scale "
            "selection beats bilinear on BOTH PSNR "
            "and SSIM at both scales on gfx1010 "
            "(%s). Timing (complete, candidates): "
            "%s. Ship: %s"
            % ("; ".join(bits), "; ".join(tbits),
               ship["reason"]))''')
rep('''    elif quality_pass:
        bits = []
        for qrec in state["quality"]:
            s0 = qrec["routes"]["syophyte/f0"]
            b0 = qrec["routes"]["bilinear/f0"]
            bits.append(
                "%s syophyte PSNR %.2f vs bilinear "
                "%.2f dB, SSIM %.4f vs %.4f"
                % (qrec["scale"], s0["psnr_db"],
                   b0["psnr_db"], s0["ssim"],
                   b0["ssim"]))
        state["verdict"] = (
            "FAIL (honest): quality PASS but timing "
            "PARTIAL/incomplete -- Syophyte Scaler v4 "
            "beats bilinear on BOTH PSNR and SSIM "
            "at both scales on gfx1010 (%s), but "''',
    '''    elif quality_pass:
        bits = []
        for qrec in state["quality"]:
            sel = qrec["selection"]
            bits.append(
                "%s selected %s (sharpness %s)"
                % (qrec["scale"], sel["selected_config"],
                   sel["selected_sharpness"]))
        state["verdict"] = (
            "FAIL (honest): quality PASS but timing "
            "PARTIAL/incomplete -- Syophyte Scaler v4 "
            "per-scale selection beats bilinear on "
            "BOTH PSNR and SSIM at both scales on "
            "gfx1010 (%s), but "''')
rep('''        bits = []
        for qrec in state["quality"]:
            s0 = qrec["routes"].get("syophyte/f0", {})
            b0 = qrec["routes"].get("bilinear/f0", {})
            bits.append(
                "%s syophyte PSNR %s vs bilinear %s "
                "dB, SSIM %s vs %s, beats-both=%s"
                % (qrec["scale"],
                   ("%.2f" % s0["psnr_db"])
                   if s0 else "n/a",
                   ("%.2f" % b0["psnr_db"])
                   if b0 else "n/a",
                   ("%.4f" % s0["ssim"])
                   if s0 else "n/a",
                   ("%.4f" % b0["ssim"])
                   if b0 else "n/a",
                   qrec["syophyte_beats_bilinear_both"
                        "_metrics"]))
        state["verdict"] = (
            "FAIL (honest): Syophyte Scaler v4 does "
            "NOT beat bilinear on both quality "
            "metrics at both scales -- %s. All "
            "numbers are in quality[]/timing[]; "
            "nothing shipped, catalog_candidate "
            "None." % "; ".join(bits))''',
    '''        bits = []
        for qrec in state["quality"]:
            sel = qrec.get("selection") or {}
            bits.append(
                "%s NO configuration cleared the "
                "scale; best-measured %s (avg PSNR "
                "%.2f dB, avg SSIM %.4f), remaining "
                "gap vs bilinear: PSNR %.3f dB, SSIM "
                "%.5f"
                % (qrec["scale"],
                   sel.get("best_measured_config"),
                   sel.get("best_avg_psnr_db", 0.0),
                   sel.get("best_avg_ssim", 0.0),
                   sel.get("best_psnr_gap_db", 0.0),
                   sel.get("best_ssim_gap", 0.0)))
        state["verdict"] = (
            "FAIL (honest): Syophyte Scaler v4 "
            "per-scale selection found NO "
            "configuration beating bilinear on "
            "both quality metrics at both scales "
            "-- %s. All candidate numbers are in "
            "quality[]/selection/timing[]; nothing "
            "shipped, catalog_candidate None."
            % "; ".join(bits))''')

# ---- 10. parent summary forwarding ----
rep('''        summary["v2_originals"] = state.get(
            "v2_originals")''',
    '''        summary["v2_originals"] = state.get(
            "v2_originals")
        summary["v3_originals"] = state.get(
            "v3_originals")
        summary["selection"] = state.get(
            "selection")''')
rep('''        log("  %s syophyte beats bilinear "
                "(both metrics): %s"''',
    '''        log("  %s v4 selection: %s"
                % (qrec["scale"],
                   (qrec.get("selection") or {})
                   .get("selected_config")))
        log("  %s syophyte beats bilinear "
                "(both metrics): %s"''')

assert text.isascii(), "non-ASCII crept in"
assert "subprocess.Popen" not in text
assert ".kill(" not in text
dst.write_text(text, encoding="utf-8")
print("wrote", dst, "lines", text.count("\n") + 1)
