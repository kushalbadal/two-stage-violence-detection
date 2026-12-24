#!/usr/bin/env python3
"""
model_def.py: Stage 2 model definition, feature loading, and the qualitative figure
(frames with skeleton overlay, stream gates and escalation curves for the most
confident true/false positive/negative test clips).

The demo scripts import build_model, make_batch and find_video from here.

python model_def.py \
  --rwf_videos <PROJECT_ROOT>/dataset/RWF-2000 \
  --rwf_s2 <PROJECT_ROOT>/pipeline_out/s2 \
  --rwf_model <checkpoint.pth> \
  --output_dir <output_dir>
"""
import argparse, warnings
from pathlib import Path
import numpy as np
warnings.filterwarnings('ignore')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ═════════════ STYLE ═════════════
PAGE_W = 7.16
plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'Times', 'DejaVu Serif'],
    'mathtext.fontset': 'stix',
    'font.size': 8,
    'axes.labelsize': 7,
    'axes.titlesize': 8,
    'xtick.labelsize': 6,
    'ytick.labelsize': 6,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.03,
    'axes.linewidth': 0.5,
    'lines.linewidth': 1.0,
})
C = {
    'blue':   '#0072B2',
    'orange': '#D55E00',
    'green':  '#009E73',
    'amber':  '#E69F00',
    'cyan':   '#56B4E9',
}
SKEL_EDGES = [
    (0,1),(0,2),(1,3),(2,4),(5,6),(5,7),(7,9),(6,8),(8,10),
    (5,11),(6,12),(11,12),(11,13),(13,15),(12,14),(14,16)
]
PCOL = ['#e41a1c','#377eb8','#4daf4a','#ff7f00','#984ea3','#a65628','#f781bf','#999']


def cspin(ax):
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)


def get_frames(vp, n=4):
    try:
        import cv2
    except ImportError:
        return []
    cap = cv2.VideoCapture(str(vp))
    tot = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if tot < 1:
        cap.release()
        return []
    idxs = np.linspace(0, max(tot - 1, 0), n, dtype=int)
    out = []
    for i in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, fr = cap.read()
        if ok:
            out.append(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
    cap.release()
    return out


def sl(d, k, s):
    if k not in d:
        return np.zeros(s, np.float32)
    a = d[k]
    o = np.zeros(s, np.float32)
    ss = tuple(
        slice(0, min(a.shape[i], s[i]))
        for i in range(min(len(a.shape), len(s)))
    )
    try:
        o[ss] = a[ss]
    except Exception:
        pass
    return o


def find_video(vdir, stem):
    if not vdir:
        return None
    vb = Path(vdir)
    vname = stem
    for px in ['fight_', 'nonfight_']:
        if vname.startswith(px):
            vname = vname[len(px):]
            break
    for ext in ['.avi', '.mp4', '.mpg']:
        for sub in ['val/Fight', 'val/NonFight', 'train/Fight', 'train/NonFight']:
            c = vb / sub / (vname + ext)
            if c.exists():
                return c
    return None


def draw_skeleton(ax, sk_frame, na_val, h, w):
    np_f = min(int(na_val), 8) if na_val > 0 else 0
    for p in range(np_f):
        kps = sk_frame[p]
        xs = kps[0::3] * w
        ys = kps[1::3] * h
        conf = kps[2::3] if len(kps) >= 51 else np.ones(17)
        v = conf > 0.01
        pc = PCOL[p % len(PCOL)]
        ax.scatter(xs[v], ys[v], s=6, c=pc, zorder=5, linewidths=0)
        for a, b in SKEL_EDGES:
            if a < 17 and b < 17 and v[a] and v[b]:
                ax.plot([xs[a], xs[b]], [ys[a], ys[b]],
                        color=pc, lw=0.8, alpha=0.85)


# ═════════════ MODEL ═════════════
def build_model(model_path, device):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class _SP(nn.Module):
        def __init__(self):
            super().__init__()
            self.enc = nn.Sequential(
                nn.Linear(887, 448), nn.LayerNorm(448), nn.GELU(), nn.Dropout(0.2),
                nn.Linear(448, 160), nn.LayerNorm(160), nn.GELU())
            self.person_attn = nn.Sequential(nn.Linear(160, 64), nn.Tanh(), nn.Linear(64, 1))

        def forward(self, pf, sp, sv, sa, np_, tm):
            B, T, P_ = sp.shape[:3]
            x = self.enc(torch.cat([pf, sp, sv, sa], -1))
            m = torch.zeros(B, T, P_, device=x.device)
            for b in range(B):
                for t in range(T):
                    n = min(int(np_[b, t].item()), P_)
                    m[b, t, :max(n, 1)] = 1.0
            a = self.person_attn(x).squeeze(-1).masked_fill(m == 0, -1e9)
            return (x * F.softmax(a, -1).unsqueeze(-1)).sum(2)

    class _IA(nn.Module):
        def __init__(self):
            super().__init__()
            self.enc = nn.Sequential(
                nn.Linear(12, 64), nn.GELU(),
                nn.Linear(64, 80), nn.LayerNorm(80), nn.GELU())

        def forward(self, inter, np_, tm):
            B, T, P_ = inter.shape[:3]
            ph = self.enc(inter)
            mk = torch.zeros(B, T, P_, P_, device=inter.device)
            for b in range(B):
                for t in range(T):
                    n = min(int(np_[b, t].item()), P_)
                    if n >= 2:
                        mk[b, t, :n, :n] = 1.0
                    for k in range(min(n, P_)):
                        mk[b, t, k, k] = 0.0
            pf = (ph * mk.unsqueeze(-1)).view(B, T, P_ * P_, -1)
            mf = mk.view(B, T, P_ * P_)
            norms = pf.norm(dim=-1).masked_fill(mf == 0, -1)
            K = min(3, P_ * P_)
            _, ti = norms.topk(K, dim=2)
            te = ti.unsqueeze(-1).expand(-1, -1, -1, pf.shape[-1])
            tf = pf.gather(2, te)
            tw = F.softmax(norms.gather(2, ti).clamp(min=0), dim=-1)
            return (tf * tw.unsqueeze(-1)).sum(2)

    class _ES(nn.Module):
        def __init__(self, ind):
            super().__init__()
            self.proj = nn.Sequential(
                nn.Linear(ind, 160), nn.LayerNorm(160), nn.GELU())
            self.pos = nn.Parameter(torch.randn(1, 64, 160) * 0.02)
            layer = nn.TransformerEncoderLayer(
                d_model=160, nhead=4, dim_feedforward=480,
                dropout=0.2, activation='gelu', batch_first=True)
            self.tf = nn.TransformerEncoder(layer, num_layers=3)
            self.esc = nn.Sequential(
                nn.Linear(160, 32), nn.GELU(),
                nn.Linear(32, 1), nn.Sigmoid())

        def forward(self, x, tm):
            x = self.proj(x)
            T_ = x.shape[1]
            x = x + self.pos[:, :T_, :]
            x = self.tf(x, src_key_padding_mask=(tm == 0))
            es = self.esc(x).squeeze(-1) * tm
            ew = es / es.sum(1, keepdim=True).clamp(min=1e-6)
            return (x * ew.unsqueeze(-1)).sum(1), es

    class _VS(nn.Module):
        def __init__(self, vd):
            super().__init__()
            self.proj = nn.Sequential(
                nn.Linear(vd, 256), nn.LayerNorm(256), nn.GELU(), nn.Dropout(0.3),
                nn.Linear(256, 160), nn.LayerNorm(160), nn.GELU(), nn.Dropout(0.3))

        def forward(self, pf, tm):
            x = self.proj(pf)
            return (x * tm.unsqueeze(-1)).sum(1) / tm.sum(1, keepdim=True).clamp(min=1)

    class _VM(nn.Module):
        def __init__(self, vd=768):
            super().__init__()
            self.skeleton = _SP()
            self.interaction = _IA()
            self.escalation = _ES(160 + 80 + 5 + 18)
            self.visual = _VS(vd)
            self.stream_gate = nn.Sequential(
                nn.Linear(14, 32), nn.GELU(),
                nn.Linear(32, 16), nn.GELU(),
                nn.Linear(16, 2), nn.Sigmoid())
            self.motion_disc = nn.Sequential(
                nn.Linear(8, 32), nn.GELU(),
                nn.Linear(32, 16), nn.GELU())
            self.classifier = nn.Sequential(
                nn.Linear(336, 192), nn.LayerNorm(192), nn.GELU(), nn.Dropout(0.35),
                nn.Linear(192, 96), nn.GELU(), nn.Dropout(0.2),
                nn.Linear(96, 2))
            self.sw_s = nn.Parameter(torch.tensor(1.0))
            self.sw_i = nn.Parameter(torch.tensor(0.8))

        def forward(self, b):
            B, T_ = b['skel_pos'].shape[:2]
            sk = self.skeleton(b['person_feats'], b['skel_pos'], b['skel_vel'],
                               b['skel_acc'], b['n_persons'], b['time_mask'])
            ia = self.interaction(b['interaction'], b['n_persons'], b['time_mask'])
            fl = b['flow'] * b['time_mask'].unsqueeze(-1)
            se = b['semantic'].unsqueeze(1).expand(-1, T_, -1)
            ti = torch.cat([
                sk * torch.sigmoid(self.sw_s),
                ia * torch.sigmoid(self.sw_i), fl, se], -1)
            eo, es = self.escalation(ti, b['time_mask'])
            vo = self.visual(b['per_frame'], b['time_mask'])
            gi = torch.cat([b['det_quality'], b['motion_ctx']], -1)
            gate = self.stream_gate(gi)
            mc = self.motion_disc(b['motion_ctx'])
            fused = torch.cat([eo * gate[:, 0:1], vo * gate[:, 1:2], mc], -1)
            return self.classifier(fused), es, gate

    ckpt = torch.load(model_path, map_location=device, weights_only=False)
    vd = ckpt.get('video_dim', 1280)
    model = _VM(vd).to(device)
    model.load_state_dict(ckpt['model_state'], strict=True)
    model.eval()
    return model, vd


def make_batch(d, vd, T, P, device):
    import torch
    b = {}
    b['skel_pos'] = torch.from_numpy(sl(d, 'skeleton_positions', (T, P, 51))).unsqueeze(0).to(device)
    b['skel_vel'] = torch.from_numpy(sl(d, 'skeleton_velocities', (T, P, 34))).unsqueeze(0).to(device)
    sa = np.zeros((T, P, 34), np.float32)
    sv_ = sl(d, 'skeleton_velocities', (T, P, 34))
    sa[1:] = sv_[1:] - sv_[:-1]
    b['skel_acc'] = torch.from_numpy(sa).unsqueeze(0).to(device)
    b['interaction'] = torch.from_numpy(sl(d, 'interaction_features', (T, P, P, 12))).unsqueeze(0).to(device)
    pf = np.zeros((T, vd), np.float32)
    if 'per_frame_features' in d:
        pp = d['per_frame_features']
        t_ = min(pp.shape[0], T)
        fd = min(pp.shape[-1], vd) if pp.ndim > 1 else 0
        if fd > 0:
            pf[:t_, :fd] = pp[:t_, :fd]
    b['per_frame'] = torch.from_numpy(pf).unsqueeze(0).to(device)
    sem = d['semantic_scores'].astype(np.float32) if 'semantic_scores' in d else np.zeros(18, np.float32)
    b['semantic'] = torch.from_numpy(sem).unsqueeze(0).to(device)
    b['flow'] = torch.from_numpy(sl(d, 'flow_features', (T, 5))).unsqueeze(0).to(device)
    b['person_feats'] = torch.from_numpy(sl(d, 'person_features', (T, P, 768))).unsqueeze(0).to(device)
    na_ = d['n_persons'] if 'n_persons' in d else np.zeros(T, np.int32)
    np_ = np.zeros(T, np.int64)
    nl = min(len(na_), T)
    np_[:nl] = na_[:nl].astype(np.int64)
    b['n_persons'] = torch.from_numpy(np_).unsqueeze(0).to(device)
    tm = np.zeros(T, np.float32)
    tm[:max(nl, 1)] = 1.0
    b['time_mask'] = torch.from_numpy(tm).unsqueeze(0).to(device)
    npf = np_[:max(nl, 1)].astype(np.float32)
    dq = np.zeros(6, np.float32)
    dq[0] = npf.mean() / 8
    dq[1] = npf.max() / 8
    dq[2] = (npf >= 2).mean()
    dq[3] = (npf == 0).mean()
    dq[4] = np.abs(sl(d, 'person_features', (T, P, 768))).mean()
    dq[5] = np.abs(sl(d, 'skeleton_velocities', (T, P, 34))).mean()
    b['det_quality'] = torch.from_numpy(dq).unsqueeze(0).to(device)
    fl_ = sl(d, 'flow_features', (T, 5))[:max(nl, 1)]
    mc = np.zeros(8, np.float32)
    if len(fl_) > 1:
        mc[0] = fl_[:, 0].mean()
        mc[1] = fl_[:, 0].std()
        mc[2] = fl_[:, 0].max()
        mc[3] = fl_[:, 2].mean()
        mc[4] = fl_[:, 3].mean()
        mc[5] = fl_[:, 4].mean()
        fd_ = np.diff(fl_[:, 0])
        mc[6] = np.abs(fd_).mean()
        mc[7] = fd_.std() if len(fd_) > 0 else 0
    b['motion_ctx'] = torch.from_numpy(mc).unsqueeze(0).to(device)
    return b, int(d['label']), max(nl, 1)


# ═════════════════════════════════════════════════
# MAIN: SCAN + DRAW
# ═════════════════════════════════════════════════
def main():
    pa = argparse.ArgumentParser()
    pa.add_argument('--rwf_videos', default='')
    pa.add_argument('--rwf_s2', default='')
    pa.add_argument('--rwf_model', default='')
    pa.add_argument('--output_dir', required=True)
    pa.add_argument('--crowded_row', action='store_true',
                    help='add a fifth row with the misclassified clip with the most detected persons')
    args = pa.parse_args()

    od = Path(args.output_dir)
    od.mkdir(parents=True, exist_ok=True)

    import torch
    import torch.nn.functional as F
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    print("  Loading model...")
    model, vd = build_model(args.rwf_model, device)
    T, P = 32, 8

    # ── Scan all val files ──
    s2p = Path(args.rwf_s2)
    vfiles = sorted((s2p / 'val').glob('*.npz')) if (s2p / 'val').exists() else []
    if not vfiles:
        for sub in sorted(s2p.iterdir()):
            if sub.is_dir():
                vfiles.extend(sorted(sub.glob('*.npz')))

    results = []
    print(f"  Scanning {len(vfiles)} files...")
    for fp in vfiles:
        d = np.load(str(fp), allow_pickle=True)
        b, label, nl = make_batch(d, vd, T, P, device)
        with torch.no_grad():
            logits, es_, gate_ = model(b)
        prob = F.softmax(logits, dim=-1)[0, 1].item()
        pred = 1 if prob >= 0.5 else 0
        cat = ('TP' if pred == 1 and label == 1 else
               'TN' if pred == 0 and label == 0 else
               'FP' if pred == 1 and label == 0 else 'FN')
        vpath = find_video(args.rwf_videos, fp.stem)
        results.append({
            'fp': fp, 'cat': cat, 'prob': prob, 'label': label, 'pred': pred,
            'es': es_[0].cpu().numpy()[:nl],
            'gate': gate_[0].cpu().numpy(),
            'skel': d.get('skeleton_positions', None),
            'na': d.get('n_persons', np.zeros(32, np.int32)),
            'nl': nl, 'vpath': vpath,
        })

    # ── Select best per category ──
    best = {}
    for cat in ['TP', 'TN', 'FP', 'FN']:
        pool = [r for r in results if r['cat'] == cat and r['vpath'] is not None]
        if not pool:
            pool = [r for r in results if r['cat'] == cat]
        if not pool:
            continue
        if cat in ['TP', 'FP']:
            pool.sort(key=lambda x: x['prob'], reverse=True)
        else:
            pool.sort(key=lambda x: x['prob'])
        best[cat] = pool[0]

    # Check of the loaded weights: deterministic accuracy at threshold 0.5.
    n_ok = sum(1 for r in results if r['pred'] == r['label'])
    print(f"  Accuracy (single deterministic pass, threshold 0.5): {n_ok}/{len(results)}")
    # Optional fifth row: the misclassified clip with the most detected persons
    # per frame (crowded-scene failure case), excluding the clips already shown.
    shown = {id(best[c]) for c in best}
    for r in results:
        r['mean_persons'] = float(np.minimum(np.asarray(r['na'][:r['nl']], float), 8).mean())
    wrong = [r for r in results if r['cat'] in ('FP', 'FN') and id(r) not in shown
             and r['vpath'] is not None]
    if wrong and args.crowded_row:
        wrong.sort(key=lambda x: (-x['mean_persons'], x['fp'].name))
        best['CR'] = wrong[0]
    rows = [cat for cat in ['TP', 'TN', 'FP', 'FN', 'CR'] if cat in best]
    import json
    dump = {}
    for cat in rows:
        r = best[cat]
        es = np.asarray(r['es'], float)
        dump[cat] = {'file': r['fp'].name, 'label': int(r['label']), 'pred': int(r['pred']),
                     'prob': float(r['prob']), 'gate_s': float(r['gate'][0]), 'gate_v': float(r['gate'][1]),
                     'esc_mean': float(es.mean()), 'esc_min': float(es.min()), 'esc_max': float(es.max()),
                     'esc_first8': float(es[:8].mean()), 'esc_last8': float(es[-8:].mean()),
                     'mean_persons': float(r['mean_persons']),
                     'frac_no_det': float((np.asarray(r['na'][:r['nl']]) == 0).mean())}
    allg = np.array([r['gate'] for r in results], float)
    alle = [np.asarray(r['es'], float) for r in results]
    dump['_all'] = {'n': len(results), 'n_correct': n_ok,
                    'gate_s_mean': float(allg[:, 0].mean()), 'gate_v_mean': float(allg[:, 1].mean()),
                    'share_gv_gt_gs': float((allg[:, 1] > allg[:, 0]).mean()),
                    'esc_range_mean_violent': float(np.mean([e.max() - e.min() for e, r in zip(alle, results) if r['label'] == 1])),
                    'esc_range_mean_nonviolent': float(np.mean([e.max() - e.min() for e, r in zip(alle, results) if r['label'] == 0])),
                    'esc_mean_violent': float(np.mean([e.mean() for e, r in zip(alle, results) if r['label'] == 1])),
                    'esc_mean_nonviolent': float(np.mean([e.mean() for e, r in zip(alle, results) if r['label'] == 0]))}
    (od / 'qualitative_cases_v1.json').write_text(json.dumps(dump, indent=1))
    if not rows:
        print("  ERROR: no cases found")
        return

    for cat in rows:
        r = best[cat]
        print(f"    {cat}: prob={r['prob']:.3f}, video={'found' if r['vpath'] else 'MISSING'}")

    # ═══════════════════════════════════════════════
    # DRAW — TESTED LAYOUT (zero overlaps guaranteed)
    # ═══════════════════════════════════════════════
    nrows = len(rows)
    # 7.5 in for four rows; the vertical layout constants
    # below are fractions of that height and are rescaled for more rows.
    FIG_H4 = 7.5
    FIG_H = FIG_H4 * (0.055 + nrows * 0.215 + 0.085) / (0.055 + 4 * 0.215 + 0.085)
    VS = FIG_H4 / FIG_H
    fig = plt.figure(figsize=(PAGE_W, FIG_H))

    META = {
        'TP': ('True\nPositive',  C['green']),
        'TN': ('True\nNegative',  C['blue']),
        'FP': ('False\nPositive', C['orange']),
        'FN': ('False\nNegative', C['amber']),
    }
    if 'CR' in best:
        META['CR'] = ('Crowded\nscene\n(' + best['CR']['cat'] + ')',
                      C['orange'] if best['CR']['cat'] == 'FP' else C['amber'])

    # ─── EXACT LAYOUT COORDINATES (tested, verified) ───
    ROW_H = 0.215 * VS
    TOP_MARGIN = 0.055 * VS

    LBL_X = 0.032       # label center x
    FR_LEFT = 0.075      # first frame left x
    FR_W = 0.120         # frame width
    FR_GAP = 0.008       # gap between frames
    FR_H = 0.17 * VS     # frame height

    GATE_LEFT = 0.610    # gate chart left (0.031 gap after frames)
    GATE_W = 0.075       # gate chart width (narrower)

    ESC_LEFT = 0.735     # escalation chart left (0.050 gap after gate)
    ESC_W = 0.245        # escalation chart width (ends at 0.980)

    PLOT_H = FR_H - 0.03 * VS  # chart height

    for ri, cat in enumerate(rows):
        r = best[cat]
        lbl_text, clr = META[cat]
        gt = 'Fight' if r['label'] == 1 else 'Non-Fight'
        pr = 'Fight' if r['pred'] == 1 else 'Non-Fight'
        ok = r['cat'] in ['TP', 'TN']

        row_bot = 1.0 - TOP_MARGIN - (ri + 1) * ROW_H

        # ── LABEL (two separate text objects — no overflow) ──
        fig.text(LBL_X, row_bot + FR_H / 2 + 0.01 * VS,
                 lbl_text,
                 ha='center', va='center',
                 fontsize=6.5, fontweight='bold', color=clr,
                 linespacing=1.3)
        fig.text(LBL_X, row_bot + FR_H / 2 - (0.035 + (0.012 if cat == 'CR' else 0)) * VS,
                 f'p = {r["prob"]:.2f}',
                 ha='center', va='center',
                 fontsize=6, color=clr)

        # ── 4 FRAMES ──
        frames = get_frames(r['vpath'], 4) if r['vpath'] else []
        for fi in range(4):
            left = FR_LEFT + fi * (FR_W + FR_GAP)
            ax = fig.add_axes([left, row_bot, FR_W, FR_H])

            if fi < len(frames):
                ax.imshow(frames[fi])

                # Last frame: skeleton overlay
                if fi == 3 and r['skel'] is not None:
                    h, w = frames[fi].shape[:2]
                    sk_idx = min(r['nl'] - 1, r['skel'].shape[0] - 1)
                    na_val = r['na'][sk_idx] if sk_idx < len(r['na']) else 0
                    draw_skeleton(ax, r['skel'][sk_idx], na_val, h, w)
                    # Label INSIDE frame (no external overflow)
                    ax.text(0.5, 0.04, 'Skeleton Overlay',
                            transform=ax.transAxes, ha='center', va='bottom',
                            fontsize=4.5, color='white', fontweight='bold',
                            bbox=dict(boxstyle='round,pad=0.15',
                                      fc='black', alpha=0.55, lw=0))

            ax.set_xticks([])
            ax.set_yticks([])

            # Border color
            if fi < 3:
                for sp in ax.spines.values():
                    sp.set_color(clr)
                    sp.set_linewidth(1.5)
            else:
                for sp in ax.spines.values():
                    sp.set_color('#555')
                    sp.set_linewidth(0.8)

        # ── GATE BARS ──
        ax_g = fig.add_axes([GATE_LEFT, row_bot + 0.02 * VS, GATE_W, PLOT_H])
        g = r['gate']
        ax_g.bar([0, 1], g,
                 color=[C['green'], C['cyan']],
                 edgecolor='#444', lw=0.4, width=0.65)
        ax_g.set_xticks([0, 1])
        ax_g.set_xticklabels(['Skel', 'Vis'], fontsize=5.5)
        ax_g.set_ylim(0, 1.15)
        ax_g.set_yticks([0, 0.5, 1.0])
        ax_g.tick_params(axis='y', labelsize=4.5, pad=1)
        for i, v in enumerate(g):
            ax_g.text(i, v + 0.04, f'{v:.2f}',
                      ha='center', fontsize=5.5, fontweight='bold')
        ax_g.set_title('Gates', fontsize=6.5, fontweight='bold',
                       pad=3)
        cspin(ax_g)

        # ── ESCALATION CURVE ──
        ax_e = fig.add_axes([ESC_LEFT, row_bot + 0.02 * VS, ESC_W, PLOT_H])
        es = r['es']
        ax_e.plot(range(len(es)), es, color=clr, lw=1.5)
        ax_e.fill_between(range(len(es)), es, alpha=0.12, color=clr)
        ax_e.axhline(y=0.5, color='#bbb', ls='--', lw=0.5, zorder=0)
        ax_e.set_ylim(-0.02, 1.08)
        ax_e.set_xlim(0, len(es) - 1)
        ax_e.set_xlabel('Frame', fontsize=6.5, labelpad=1)
        ax_e.set_ylabel('Escalation Score', fontsize=6, labelpad=2)
        ax_e.set_yticks([0, 0.5, 1.0])
        ax_e.tick_params(labelsize=5.5)
        cspin(ax_e)

        # Verdict
        verdict = 'CORRECT' if ok else 'WRONG'
        vc = C['green'] if ok else C['orange']
        ax_e.set_title(
            f'GT: {gt}  ->  Pred: {pr}  ({verdict})',
            fontsize=6.5, fontweight='bold', color=vc, pad=4)

    # ── MAIN TITLE ──
    fig.text(
        0.5, 1.0 - TOP_MARGIN / 2.5,
        'Qualitative Analysis:  Frames  ->  Skeleton  ->  Gates  ->  Escalation  ->  Prediction',
        ha='center', va='center', fontsize=9.5, fontweight='bold')

    # ── SAVE ──
    for ext in ['pdf', 'png']:
        fig.savefig(od / f'fig_qualitative.{ext}')
    plt.close(fig)
    print(f"  Done: {od}/fig_qualitative.pdf")


if __name__ == '__main__':
    main()