#!/usr/bin/env python3
"""Assemble the 9070 XT speed-story video: per-scene drawtext overlays with the
exact ledger numbers, concat, narration + synthesized music bed + SFX."""
import os, subprocess, sys

BASE = os.path.dirname(os.path.abspath(__file__))
BOLD = '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'
REG = '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
FRAMES = {1: 180, 2: 233, 3: 161, 4: 195, 5: 214, 6: 161, 7: 211, 8: 231, 9: 200}
FPS = 24

# (start_sec, text, size, y, bold) per scene; text drawn centered, white on black border
OVERLAYS = {
    1: [
        (2.2, 'kernel bench · one GEMM shape: 1024×2048×2048', 17, 46, False),
        (2.2, '45.6 TF (picked)', 32, 84, True),
        (3.0, '159.2 TF (already owned)', 32, 130, True),
        (4.4, '12 of 400 test runs silently wrong', 18, 872, False),
    ],
    2: [
        (1.2, '749 candidate kernels swept,', 26, 84, True, 5.5),
        (1.2, 'shape by shape', 26, 122, True, 5.5),
        (5.6, '+15% on paper → 0.987× on the retest', 24, 84, True),
        (5.6, '— clock drift', 24, 120, True),
        (5.6, 'interleaved A/B · 4096×512×4096', 17, 872, False),
    ],
    3: [
        (1.2, '34.36 → 115.95 TF', 32, 84, True),
        (2.2, '62.60 → 121.53 TF', 32, 130, True),
        (3.2, '65.88 → 128.28 TF', 32, 176, True),
        (4.4, '14 corrected picks installed', 24, 240, True),
        (4.4, 'stock untouched, fully reversible', 24, 276, True),
        (4.4, 'kernel bench · A/B-confirmed fix', 17, 850, False),
        (4.4, '1024×2048×2048 · 256×4096×4096 · 1024×4096×4096', 15, 876, False),
    ],
    4: [
        (1.8, '~1 in 5,000 internal', 28, 84, True),
        (1.8, 'calculations corrupted', 28, 122, True),
        (4.4, '12 of 400 vs 0 of 400', 30, 176, True),
        (4.4, 'on the fixed stack', 30, 218, True),
        (4.4, 'Qwen4 prefill probe · shared-expert projections', 16, 850, False),
        (5.2, 'guard cost: no measured speed loss', 17, 876, False),
    ],
    5: [
        (2.9, "10 = won't even load", 30, 84, True),
        (5.3, '20 = 49.16 tok/s', 30, 130, True),
        (7.3, '30 = 33.90 tok/s', 30, 176, True),
        (1.0, 'real generation · llama-bench tg128 · Qwen4-35B-A3B, warm', 15, 850, False),
        (1.0, '128K context · KV cache q8_0', 16, 876, False),
    ],
    6: [
        (2.2, '115.22 ± 0.09 tok/s', 34, 96, True),
        (2.2, 'real generation · Qwen2.5-3B Q8_0 · tg128', 16, 850, False),
        (3.0, 'fully resident in 16 GB · FP16: 78.16 tok/s', 16, 876, False),
    ],
    7: [
        (1.8, '≈48.6 tok/s warm peak', 30, 84, True),
        (3.8, 'campaign range across runs:', 24, 140, True),
        (3.8, '44.6–47.97 tok/s', 24, 174, True),
        (6.2, 'challenger: 29.64 vs champion 44.72 tok/s', 20, 232, True),
        (6.2, 'real generation · Qwen4-35B-A3B champion config, tg128', 15, 850, False),
        (6.2, 'trunkmix trial, same session', 16, 876, False),
    ],
    8: [
        (2.2, 'beats stock on 17 of 17 shapes', 26, 84, True),
        (2.2, '(up to 3.41×)', 26, 120, True),
        (5.8, 'the holdout: 81.50 vs 83.49 TF', 26, 176, True),
        (7.4, 'built, graded, shelved — not installed', 22, 240, True),
        (2.2, 'kernel bench · interleaved A/B', 16, 850, False),
        (5.8, 'holdout shape: 128×4096×4096', 16, 876, False),
    ],
    9: [
        (1.6, '115.22 tok/s resident', 28, 84, True),
        (2.4, '≈48.6 tok/s at 128K spill', 28, 128, True),
        (3.2, 'one card, fully measured', 22, 176, True),
        (5.8, 'The Card That Was Running', 30, 380, True),
        (5.8, 'in the Wrong Gear', 30, 424, True),
        (5.8, 'measured on one rig: RX 9070 XT, ROCm 7.2.4', 16, 850, False),
        (5.8, 'your numbers may vary', 16, 876, False),
    ],
}

def run(cmd):
    print('+', ' '.join(cmd[:6]), '...', flush=True)
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stderr[-3000:]); sys.exit(1)

def scene_video(n):
    dur = FRAMES[n] / FPS
    txtdir = os.path.join(BASE, 'ovl'); os.makedirs(txtdir, exist_ok=True)
    filters = []
    for i, entry in enumerate(OVERLAYS[n]):
        t0, text, size, y, bold = entry[:5]
        t1 = entry[5] if len(entry) > 5 else dur
        tf = os.path.join(txtdir, f's{n}_{i}.txt')
        with open(tf, 'w') as f: f.write(text.replace('%', '\\%'))  # drawtext textfile escape for %
        font = BOLD if bold else REG
        filters.append(
            f"drawtext=fontfile={font}:textfile={tf}:fontsize={size}:fontcolor=white:"
            f"borderw=2:bordercolor=black:x=(w-text_w)/2:y={y}:enable='between(t,{t0},{t1})'")
    vf = ','.join(filters) if filters else 'null'
    out = os.path.join(BASE, f'scene{n}.mp4')
    run(['ffmpeg', '-v', 'error', '-y', '-framerate', str(FPS),
         '-i', os.path.join(BASE, 'renders', f's{n}', 'frame_%04d.png'),
         '-vf', vf, '-t', str(dur), '-c:v', 'libx264', '-crf', '17',
         '-pix_fmt', 'yuv420p', '-r', str(FPS), out])
    return out

def main():
    parts = [scene_video(n) for n in range(1, 10)]
    listf = os.path.join(BASE, 'concat.txt')
    with open(listf, 'w') as f:
        for p in parts: f.write(f"file '{p}'\n")
    silent = os.path.join(BASE, 'video_silent.mp4')
    run(['ffmpeg', '-v', 'error', '-y', '-f', 'concat', '-safe', '0', '-i', listf,
         '-c', 'copy', silent])

    # ---- audio ----
    starts = {}
    acc = 0
    for n in range(1, 10):
        starts[n] = acc / FPS; acc += FRAMES[n]
    total = acc / FPS
    inputs = []
    chains = []
    # narration
    labels = []
    for n in range(1, 10):
        inputs += ['-i', os.path.join(BASE, 'narr', f'narr{n}.wav')]
        idx = n  # input 0 is the silent video; narration files are inputs 1..9
        delay = int((starts[n] + 0.5) * 1000)
        chains.append(f'[{idx}:a]aresample=48000,adelay={delay}|{delay},volume=1.0[n{n}]')
        labels.append(f'[n{n}]')
    # music bed: soft detuned pad, very low
    midx = 10  # first lavfi music input (after silent video + 9 narration files)
    inputs += ['-f', 'lavfi', '-i', f'sine=frequency=110:duration={total:.2f}',
               '-f', 'lavfi', '-i', f'sine=frequency=164.81:duration={total:.2f}',
               '-f', 'lavfi', '-i', f'sine=frequency=220:duration={total:.2f}']
    chains.append(f'[{midx}:a][{midx+1}:a][{midx+2}:a]amix=inputs=3:normalize=0,'
                  f'lowpass=f=600,volume=0.045,tremolo=f=0.13:d=0.35[mus]')
    labels.append('[mus]')
    # SFX
    sfx = [
        (starts[2] + 5.9, "aevalsrc='0.3*sin(2*PI*(900*t-535*t*t))':d=0.7", 0.20),  # trophy deflate sweep
        (starts[3] + 4.35, "sine=frequency=90:duration=0.16", 0.5),               # stamp thud
        (starts[5] + 4.45, "aevalsrc='0.3*sin(2*PI*(300*t+2500*t*t))':d=0.12", 0.18),  # backpack pop
        (starts[9] + 7.85, "sine=frequency=1560:duration=0.3", 0.16),            # wink ping
    ]
    for j, (t, src, vol) in enumerate(sfx):
        inputs += ['-f', 'lavfi', '-i', src]
        idx = midx + 3 + j
        delay = int(t * 1000)
        chains.append(f'[{idx}:a]aresample=48000,adelay={delay}|{delay},volume={vol}[x{j}]')
        labels.append(f'[x{j}]')
    chains.append(''.join(labels) + f'amix=inputs={len(labels)}:normalize=0,alimiter=limit=0.95[aout]')
    final = os.path.join(BASE, 'final.mp4')
    run(['ffmpeg', '-v', 'error', '-y', '-i', silent] + inputs +
        ['-filter_complex', ';'.join(chains), '-map', '0:v', '-map', '[aout]',
         '-c:v', 'copy', '-c:a', 'aac', '-b:a', '160k', '-t', f'{total:.2f}', final])
    print('FINAL:', final)

if __name__ == '__main__':
    main()
