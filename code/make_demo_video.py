#!/usr/bin/env python3
"""Render the portfolio demo video (1280x720, 30 fps, H.264).

For each demo clip, the video plays the clip with person boxes, poses and blurred
faces. Beside it, it shows the Stage 1 signals as the sampled frames arrive (persons,
optical-flow motion). After the 5-second clip it shows the Stage 2 output: per-frame
escalation weights, stream gates and the clip-level violence probability.

Inputs (produced by scan_clips.py and pose_all.py):
  clips.json  per-clip model output on the RWF-2000 test split (trained standard-split model)
  pose.json   per-frame YOLOv8x-Pose detections of the demo clips (display and face blurring only;
              the classifier itself uses the 32 frames sampled by Stage 1)

usage: python make_demo_video.py clips.json pose.json <stage2_feature_dir> <architecture.png> <out.mp4>
"""
import json, subprocess, sys
from pathlib import Path
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont, ImageFilter

W, H, FPS = 1280, 720, 30
FD = '/usr/share/fonts/truetype/dejavu/'
def font(sz, bold=False):
    return ImageFont.truetype(FD + ('DejaVuSans-Bold.ttf' if bold else 'DejaVuSans.ttf'), sz)

# Dark-mode chart palette (surfaces, inks, categorical slots, status colours).
PAGE, CARD, INK, INK2 = '#0b0b0b', '#191919', '#efefef', '#9c9c9c'
GRID, AXIS, RING = '#303030', '#474747', '#2a2a2a'
BLUE, ORANGE = '#338ced', '#e76624'
GOOD, CRIT = '#0aac23', '#dc3c3d'
PCOL = ['#338ced', '#e76624', '#00a888', '#d28e05', '#e24d8b', '#0aac23', '#9887ef', '#eb6263']
EDGES = [(0,1),(0,2),(1,3),(2,4),(5,6),(5,7),(7,9),(6,8),(8,10),(5,11),(6,12),(11,12),(11,13),(13,15),(12,14),(14,16)]

DEMO = [  # clip, short description shown on the slate, note on the verdict card
    ('fight_TYRFDVD_1113', 'Office, assault', None),
    ('nonfight_etyiEs3j8x8_2', 'Bus door, fast movement, no fight', None),
    ('fight_0Ow4cotKOuw_4', 'Bar, brawl with many people', None),
    ('fight_SJRnWfHAx_E_1', 'Elevator, fight in grayscale footage', None),
    ('fight_g6jdqkcdgqk_3', 'Night infrared camera, crowded scene',
     'Failure case: low light and crowding (the weakness measured in the robustness tests)'),
]

def hx(c):
    c = c.lstrip('#'); return tuple(int(c[i:i+2], 16) for i in (0, 2, 4))

def rrect(d, box, fill=CARD, r=14, outline=RING):
    d.rounded_rectangle(box, r, fill=fill, outline=outline, width=1)

# ---------------- face blurring ----------------
def head_regions(det, kconf=0.25):
    out = []
    for b, s, k in zip(det['b'], det['s'], det['k']):
        b = np.array(b); k = np.array(k); bw, bh = b[2]-b[0], b[3]-b[1]
        hk = k[:5][k[:5, 2] > kconf]
        if len(hk):
            c = hk[:, :2].mean(0); spread = np.ptp(hk[:, 0]) if len(hk) > 1 else 0
            r = max(spread * 1.7, bw * 0.24, 10)
        elif s > 0.3:
            c = np.array([(b[0]+b[2])/2, b[1] + 0.12*bh]); r = max(bw * 0.26, 10)
        else:
            continue
        out.append((float(c[0]), float(c[1]), float(r)))
    return out

def blur_faces(img, regions):
    if not regions: return img
    h, w = img.shape[:2]
    small = cv2.resize(img, (max(1, w // 14), max(1, h // 14)), interpolation=cv2.INTER_AREA)
    pix = cv2.GaussianBlur(cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST), (0, 0), 6)
    mask = np.zeros((h, w), np.float32)
    for x, y, r in regions:
        cv2.circle(mask, (int(x), int(y)), int(r), 1.0, -1, cv2.LINE_AA)
    mask = cv2.GaussianBlur(mask, (0, 0), 3)[..., None]
    return (img * (1 - mask) + pix * mask).astype(np.uint8)

# ---------------- drawing helpers ----------------
def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    u = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - ix*iy
    return ix*iy / u if u > 0 else 0

def track_ids(dets, min_conf=0.35, max_gap=8):
    """Greedy IoU tracker; returns per detection a colour slot that stays with the person."""
    tracks, nxt, out, colour = {}, 0, [], {}   # id -> (box, last frame); id -> colour slot
    for fi, det in enumerate(dets):
        ids = [-1] * len(det['b'])
        order = sorted([i for i, s in enumerate(det['s']) if s >= min_conf], key=lambda i: -det['s'][i])
        used = set()
        for i in order:
            best, bi = 0.25, None
            for tid, (tb, tf) in tracks.items():
                if tid in used or fi - tf > max_gap: continue
                v = iou(det['b'][i], tb)
                if v > best: best, bi = v, tid
            if bi is None:
                bi, nxt = nxt, nxt + 1
                busy = {colour[t] for t, (tb, tf) in tracks.items() if fi - tf <= max_gap}
                colour[bi] = next((c for c in range(len(PCOL)) if c not in busy), bi % len(PCOL))
            used.add(bi); tracks[bi] = (det['b'][i], fi); ids[i] = colour[bi]
        out.append(ids)
    return out

def draw_overlay(d, det, ids, sx, sy, ox, oy, min_conf=0.35):
    for b, s, k, tid in zip(det['b'], det['s'], det['k'], ids):
        if s < min_conf or tid < 0: continue
        col = PCOL[tid % len(PCOL)]
        x0, y0, x1, y1 = b
        d.rectangle([ox+x0*sx, oy+y0*sy, ox+x1*sx, oy+y1*sy], outline=col, width=2)
        k = np.array(k)
        for a, c in EDGES:
            if k[a, 2] > 0.3 and k[c, 2] > 0.3:
                d.line([ox+k[a,0]*sx, oy+k[a,1]*sy, ox+k[c,0]*sx, oy+k[c,1]*sy], fill=col, width=3)
        for j in range(5, 17):
            if k[j, 2] > 0.3:
                x, y = ox+k[j,0]*sx, oy+k[j,1]*sy
                d.ellipse([x-3, y-3, x+3, y+3], fill=col, outline=CARD)

def text(d, xy, s, sz=14, fill=INK, bold=False, anchor='la'):
    d.text(xy, s, font=font(sz, bold), fill=fill, anchor=anchor)

def bar(d, x, y, w, h, frac, col, bg=GRID):
    d.rounded_rectangle([x, y, x+w, y+h], h//2, fill=bg)
    if frac > 0.005:
        d.rounded_rectangle([x, y, x+max(h, w*min(frac, 1)), y+h], h//2, fill=col)

def ease(t):
    t = min(max(t, 0), 1); return 1 - (1 - t) ** 3

# ---------------- frame composition ----------------
VX, VY, VW, VH = 24, 76, 800, 450   # video panel
RX, RW = 848, 408                   # right column

def compose(fr_rgb, det, ids, info, flow, ci, n_clips, desc, note, t_play, k_done, analysis_t, slate=0.0):
    """analysis_t: None during playback, else seconds since the clip ended."""
    img = Image.new('RGB', (W, H), PAGE); d = ImageDraw.Draw(img)
    # header
    text(d, (24, 18), 'Two-Stage Video Violence Detection', 24, bold=True)
    text(d, (24, 50), 'Demo on RWF-2000 test clips (not used for training)  ·  faces blurred', 13, INK2)
    text(d, (W-24, 22), f'Clip {ci+1} / {n_clips}', 16, INK2, anchor='ra')
    # video
    rrect(d, [VX-1, VY-1, VX+VW+1, VY+VH+1], fill='#000000', r=10)
    fh, fw = fr_rgb.shape[:2]; s = min(VW/fw, VH/fh); nw, nh = int(fw*s), int(fh*s)
    ox, oy = VX + (VW-nw)//2, VY + (VH-nh)//2
    img.paste(Image.fromarray(cv2.resize(fr_rgb, (nw, nh), interpolation=cv2.INTER_AREA)), (ox, oy))
    draw_overlay(d, det, ids, s, s, ox, oy)
    npers = sum(1 for sc in det['s'] if sc >= 0.35)
    # video tags
    tag = f'{t_play:4.1f} s / 5.0 s'
    d.rounded_rectangle([VX+10, VY+10, VX+150, VY+36], 8, fill='#000000')
    col = CRIT if analysis_t is None else INK2
    d.ellipse([VX+20, VY+18, VX+30, VY+28], fill=col)
    text(d, (VX+38, VY+14), tag, 13, INK)
    d.rounded_rectangle([VX+VW-170, VY+10, VX+VW-10, VY+36], 8, fill='#000000')
    text(d, (VX+VW-90, VY+14), f'{npers} person{"s" if npers != 1 else ""} detected', 13, INK, anchor='ma')

    # ---- timeline card: Stage 1 motion strip + Stage 2 escalation strip (shared x axis) ----
    cx, cy, cw, ch = 24, 540, 800, 158
    rrect(d, [cx, cy, cx+cw, cy+ch])
    px0, px1 = cx+190, cx+cw-18; n = len(info['esc'])
    xs = [px0 + (px1-px0) * i / (n-1) for i in range(n)]
    # strip 1: motion bars
    s1y, s1h = cy+16, 52
    text(d, (cx+16, s1y+8), 'Motion', 13, INK, bold=True)
    text(d, (cx+16, s1y+27), 'optical flow, Stage 1', 11, INK2)
    d.line([px0, s1y+s1h, px1, s1y+s1h], fill=AXIS, width=1)
    fm = max(flow.max(), 1e-6)
    for i in range(n):
        if i < k_done:
            hgt = max(2, s1h * flow[i] / fm)
            d.rounded_rectangle([xs[i]-7, s1y+s1h-hgt, xs[i]+7, s1y+s1h], 3, fill=BLUE)
        else:
            d.rounded_rectangle([xs[i]-7, s1y+s1h-2, xs[i]+7, s1y+s1h], 1, fill=GRID)
    # strip 2: escalation weights
    s2y, s2h = cy+84, 52
    text(d, (cx+16, s2y+8), 'Escalation weight', 13, INK, bold=True)
    text(d, (cx+16, s2y+27), 'temporal pooling, Stage 2', 11, INK2)
    d.line([px0, s2y+s2h, px1, s2y+s2h], fill=AXIS, width=1)
    d.line([px0, s2y, px1, s2y], fill=GRID, width=1)
    text(d, (px0-6, s2y), '1', 10, INK2, anchor='rm'); text(d, (px0-6, s2y+s2h), '0', 10, INK2, anchor='rm')
    if analysis_t is not None:
        a = ease(analysis_t / 0.8); m = max(1, int(round(a * n)))
        pts = [(xs[i], s2y + s2h * (1 - info['esc'][i])) for i in range(m)]
        if len(pts) > 1:
            d.line(pts, fill=ORANGE, width=3, joint='curve')
        for p in pts[-1:]:
            d.ellipse([p[0]-4, p[1]-4, p[0]+4, p[1]+4], fill=ORANGE, outline=CARD, width=2)
    else:
        text(d, ((px0+px1)/2, s2y+s2h/2), 'computed after the whole clip', 12, INK2, anchor='mm')
    text(d, (px1, cy+ch-4), 'sampled frame 1 … 32', 10, INK2, anchor='rd')

    # ---- right column ----
    # Stage 1 card
    y = 76; rrect(d, [RX, y, RX+RW, y+196])
    text(d, (RX+18, y+14), 'Stage 1', 15, INK, bold=True)
    text(d, (RX+86, y+16), 'frozen pretrained models', 13, INK2)
    rows = [('Persons + 17 keypoints', 'YOLOv8x-Pose'), ('Scene features', 'VideoMAE-Huge'),
            ('Person appearance', 'CLIP ViT-L/14'), ('Motion', 'Farneback flow')]
    for i, (a_, b_) in enumerate(rows):
        yy = y + 46 + i * 26
        done = k_done > 0
        d.ellipse([RX+20, yy+4, RX+30, yy+14], fill=BLUE if done else GRID)
        text(d, (RX+40, yy), a_, 13, INK); text(d, (RX+RW-18, yy), b_, 12, INK2, anchor='ra')
    text(d, (RX+18, y+156), f'Sampled frames  {k_done} / 32', 13, INK)
    bar(d, RX+180, y+160, RW-198, 10, k_done / 32, BLUE)

    # Stage 2 card
    y = 284; rrect(d, [RX, y, RX+RW, y+148])
    text(d, (RX+18, y+14), 'Stage 2', 15, INK, bold=True)
    text(d, (RX+86, y+16), 'classifier, 1.78M parameters', 13, INK2)
    if analysis_t is None:
        text(d, (RX+RW/2, y+82), 'waiting for the 32 sampled frames', 13, INK2, anchor='mm')
    else:
        a = ease(analysis_t / 0.8)
        gs, gv = info['gate']
        text(d, (RX+18, y+50), 'Stream gates (from detection quality)', 12, INK2)
        for i, (lab, g, col) in enumerate([('Skeleton stream', gs, '#00a888'), ('Visual stream', gv, BLUE)]):
            yy = y + 74 + i * 26
            text(d, (RX+18, yy), lab, 13, INK)
            bar(d, RX+150, yy+3, RW-230, 10, g * a, col)
            text(d, (RX+RW-18, yy), f'{g*a:.2f}', 13, INK, anchor='ra')
        text(d, (RX+18, y+124), 'One forward pass: 3.2 ms on an RTX 4090', 11, INK2)

    # Verdict card
    y = 444; rrect(d, [RX, y, RX+RW, y+254])
    text(d, (RX+18, y+14), 'Verdict for the whole clip', 15, INK, bold=True)
    if analysis_t is None:
        text(d, (RX+RW/2, y+130), '–', 40, GRID, anchor='mm')
    else:
        p = info['prob']; a = ease((analysis_t - 0.3) / 0.9)
        text(d, (RX+18, y+52), 'Violence probability', 13, INK2)
        text(d, (RX+RW-18, y+48), f'{p*a:.2f}', 22, INK, bold=True, anchor='ra')
        bar(d, RX+18, y+84, RW-36, 14, p * a, CRIT if p >= 0.5 else GOOD)
        tx = RX+18+(RW-36)*0.5; d.line([tx, y+78, tx, y+104], fill=INK2, width=2)
        text(d, (tx, y+108), 'threshold 0.5', 10, INK2, anchor='ma')
        if analysis_t > 1.2:
            fight = info['pred'] == 1
            col = CRIT if fight else GOOD
            d.rounded_rectangle([RX+18, y+130, RX+RW-18, y+178], 10, fill=col)
            text(d, (RX+RW/2, y+154), ('⚠  FIGHT' if fight else '✓  NO FIGHT'), 22, '#ffffff', bold=True, anchor='mm')
            ok = info['pred'] == info['label']
            gt = 'Fight' if info['label'] == 1 else 'No fight'
            text(d, (RX+18, y+192), f'Ground truth: {gt}', 13, INK)
            text(d, (RX+RW-18, y+192), '✓ correct' if ok else '✗ wrong', 13, GOOD if ok else CRIT, bold=True, anchor='ra')
            if note:
                lines = wrap(note, 46)
                for i, l in enumerate(lines[:2]):
                    text(d, (RX+18, y+214 + i*17), l, 11, INK2)
    # slate (clip title) fades in over the first frames
    if slate > 0:
        ov = Image.new('RGBA', (W, H), (0, 0, 0, 0)); od = ImageDraw.Draw(ov)
        al = int(215 * slate)
        od.rounded_rectangle([VX+VW/2-300, VY+VH/2-52, VX+VW/2+300, VY+VH/2+52], 14, fill=(11, 11, 11, al))
        od.text((VX+VW/2, VY+VH/2-16), f'Clip {ci+1}', font=font(16, True), fill=(156, 156, 156, int(255*slate)), anchor='mm')
        od.text((VX+VW/2, VY+VH/2+14), desc, font=font(22, True), fill=(239, 239, 239, int(255*slate)), anchor='mm')
        img = Image.alpha_composite(img.convert('RGBA'), ov).convert('RGB')
    return img

def wrap(s, n):
    out, cur = [], ''
    for w_ in s.split():
        if len(cur) + len(w_) + 1 > n: out.append(cur); cur = w_
        else: cur = (cur + ' ' + w_).strip()
    return out + ([cur] if cur else [])

# ---------------- title / end cards ----------------
def card_title(arch, t):
    img = Image.new('RGB', (W, H), PAGE); d = ImageDraw.Draw(img)
    text(d, (W/2, 60), 'Two-Stage Video Violence Detection', 36, bold=True, anchor='mm')
    text(d, (W/2, 102), 'Multi-stream feature fusion and a temporal escalation transformer', 18, INK2, anchor='mm')
    text(d, (W/2, 134), 'Kushal Badal et al.  ·  North Carolina A&T State University  ·  manuscript under review', 14, INK2, anchor='mm')
    a = arch.copy(); a.thumbnail((1100, 372)); bx = (W - a.width)//2
    d.rounded_rectangle([bx-14, 160, bx+a.width+14, 160+a.height+28], 14, fill='#ffffff')
    img.paste(a, (bx, 174))
    kp = [('94.00%', 'accuracy, RWF-2000 standard split'), ('1.78M', 'trainable parameters (199× fewer than CUE-Net)'),
          ('97.20%', 'one model trained on five datasets')]
    yk = 160 + a.height + 48; cw = 380
    for i, (v, l) in enumerate(kp):
        x = W/2 + (i-1) * (cw + 16)
        rrect(d, [x-cw/2, yk, x+cw/2, yk+86])
        text(d, (x, yk+32), v, 30, INK, bold=True, anchor='mm'); text(d, (x, yk+66), l, 13, INK2, anchor='mm')
    return fade(img, t, 5.0)

def card_end(t):
    img = Image.new('RGB', (W, H), PAGE); d = ImageDraw.Draw(img)
    text(d, (W/2, 70), 'How it works', 32, bold=True, anchor='mm')
    items = [('Stage 1', 'Frozen detectors and encoders (YOLOv8-Pose, VideoMAE, CLIP, optical flow) turn 32 frames per clip into feature streams, once per video.'),
             ('Stage 2', 'A 1.78M-parameter model fuses skeleton, interaction, motion and appearance streams with a temporal transformer, escalation-weighted pooling and adaptive gates.'),
             ('Evaluation', 'Five public datasets (5,501 clips): same-domain, cross-dataset, leave-one-dataset-out, five-seed ablations and robustness to low light and occlusion.')]
    for i, (h, s) in enumerate(items):
        y = 130 + i * 118
        rrect(d, [140, y, W-140, y+100])
        text(d, (170, y+20), h, 18, BLUE, bold=True)
        for j, l in enumerate(wrap(s, 100)):
            text(d, (170, y+50 + j*22), l, 15, INK)
    kp = [('94.00%', 'RWF-2000'), ('99.50%', 'RLVS (5-fold)'), ('93.67%', 'SCFD (5-fold)'), ('4.5 s', 'per 5-s clip, end to end')]
    for i, (v, l) in enumerate(kp):
        x = 140 + i * ((W-280)/4) + (W-280)/8
        text(d, (x, 534), v, 30, INK, bold=True, anchor='mm'); text(d, (x, 566), l, 13, INK2, anchor='mm')
    text(d, (W/2, 640), 'Kushal Badal  ·  Computer vision and deep learning research', 16, INK2, anchor='mm')
    return fade(img, t, 5.0)

def fade(img, t, dur, f=0.4):
    a = min(1.0, t / f, (dur - t) / f)
    if a >= 1: return img
    return Image.blend(Image.new('RGB', img.size, PAGE), img, max(a, 0))

# ---------------- main ----------------
def main():
    clips_json, pose_json, s2dir, arch_png, out = sys.argv[1:6]
    R = {r['clip']: r for r in json.load(open(clips_json))}
    P = json.load(open(pose_json))
    arch = Image.open(arch_png).convert('RGB')
    ff = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
                           '-s', f'{W}x{H}', '-r', str(FPS), '-i', '-', '-c:v', 'libx264', '-preset', 'slow',
                           '-crf', '21', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', out], stdin=subprocess.PIPE)
    put = lambda im: ff.stdin.write(np.asarray(im, np.uint8).tobytes())
    for i in range(int(5.0 * FPS)):
        put(card_title(arch, i / FPS))
    for ci, (clip, desc, note) in enumerate(DEMO):
        info, dets = R[clip], P[clip]
        flow = np.load(Path(s2dir) / f'{clip}.npz')['flow_features'][:, 0].astype(float)
        fidx = np.array(info['frame_indices'])
        cap = cv2.VideoCapture(info['video']); frames = []
        while True:
            ok, f = cap.read()
            if not ok: break
            frames.append(f)
        nf = len(frames)
        heads = [head_regions(dt) for dt in dets]
        tids = track_ids(dets)
        def render(fi, analysis_t, slate=0.0):
            reg = [r for j in range(max(0, fi-3), min(nf, fi+4)) for r in heads[j]]
            fr = blur_faces(frames[fi], reg)
            k = int((fidx <= fi).sum())
            return compose(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB), dets[fi], tids[fi], info, flow, ci, len(DEMO),
                           desc, note, min(fi / FPS, 5.0), k, analysis_t, slate)
        SL = int(1.4 * FPS)
        for j in range(SL):   # slate over the first frame
            s_ = min(1.0, j / 6, (SL - j) / 8)
            im = render(0, None, s_)
            put(fade(im, j / FPS, 99) if ci == 0 else im)
        for fi in range(nf):
            put(render(fi, None))
        for j in range(int(3.4 * FPS)):
            im = render(nf - 1, j / FPS)
            put(fade(im, j / FPS + 10, 10 + 3.4, f=0.25) if j > 3.4 * FPS - 8 else im)
        print(clip, 'prob', round(info['prob'], 3), flush=True)
    for i in range(int(5.0 * FPS)):
        put(card_end(i / FPS))
    ff.stdin.close(); ff.wait()

if __name__ == '__main__':
    main()
