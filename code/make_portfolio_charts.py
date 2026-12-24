#!/usr/bin/env python3
"""Portfolio charts. Every value is copied from the tables of the manuscript
(table numbers in the comments); nothing is recomputed here.

usage: python make_portfolio_charts.py <output_dir>
"""
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
INK, INK2, GRID, AXIS = '#191919', '#666666', '#e7e7e7', '#c2c2c2'
BLUE, ORANGE, RED, GRAY = '#257de0', '#f47230', '#ec4647', '#b4b4b4'
SEQ = ['#cce3fd', '#9dc8f7', '#6aabf1', '#338ced', '#2370cd', '#1757ac', '#0e3d7e']
plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 11, 'axes.edgecolor': AXIS, 'axes.labelcolor': INK2,
    'xtick.color': INK2, 'ytick.color': INK2, 'text.color': INK, 'axes.titleweight': 'bold',
    'axes.titlesize': 14, 'axes.titlelocation': 'left', 'axes.titlepad': 30, 'figure.dpi': 200,
    'savefig.dpi': 200, 'savefig.bbox': 'tight', 'savefig.pad_inches': 0.25, 'axes.spines.top': False,
    'axes.spines.right': False,
})

def sub(ax, s):
    ax.text(0, 1.025, s, transform=ax.transAxes, fontsize=10, color=INK2, va='bottom')

def save(fig, name):
    fig.savefig(OUT / f'{name}.png', facecolor='white'); plt.close(fig)

# 1. Comparison with published results on RWF-2000 (Table 6, standard split)
m = [('ConvLSTM', 77.00), ('I3D', 83.40), ('Flow Gated', 87.25), ('SPIL', 89.30), ('Video Swin', 91.25),
     ('ACTION-VST', 93.59), ('CUE-Net (354M trainable params)', 94.00), ('This work (1.78M trainable params)', 94.00)]
fig, ax = plt.subplots(figsize=(8.5, 4.6))
y = np.arange(len(m))
cols = [BLUE if 'This work' in n else GRAY for n, _ in m]
ax.barh(y, [v for _, v in m], color=cols, height=0.62, edgecolor='white', linewidth=2)
for i, (n, v) in enumerate(m):
    ax.text(v + 0.3, i, f'{v:.2f}', va='center', fontsize=10, color=INK, fontweight='bold' if 'This' in n else 'normal')
ax.set_yticks(y, [n for n, _ in m]); ax.set_xlim(70, 97); ax.set_xlabel('Accuracy (%)')
ax.xaxis.grid(True, color=GRID); ax.set_axisbelow(True); ax.tick_params(axis='y', length=0)
ax.set_title('RWF-2000: accuracy compared with published methods'); sub(ax, 'Standard 80/20 split; prior results as listed by CUE-Net. This work: best run; 93.45 ± 0.37 over five seeds')
save(fig, 'p1_rwf2000_comparison')

# 2. Trainable parameters (Table 9), log scale
fig, ax = plt.subplots(figsize=(8.5, 2.6))
rows = [('CUE-Net', 354e6, GRAY, '354M  ·  94.00%'), ('MSTFDet', 32.6e6, GRAY, '32.6M'),
        ('This work (Stage 2)', 1.78e6, BLUE, '1.78M  ·  94.00%')]
for i, (n, v, c, l) in enumerate(rows):
    ax.barh(i, v, color=c, height=0.6, edgecolor='white', linewidth=2)
    ax.text(v * 1.15, i, l, va='center', fontsize=10, fontweight='bold' if c == BLUE else 'normal')
ax.set_xscale('log'); ax.set_xlim(1e6, 3e9); ax.set_yticks(range(3), [r[0] for r in rows])
ax.set_xlabel('Trainable parameters (log scale)'); ax.tick_params(axis='y', length=0)
ax.xaxis.grid(True, color=GRID, which='major'); ax.set_axisbelow(True)
ax.set_title('199× fewer trainable parameters than CUE-Net at the same accuracy')
sub(ax, 'Frozen Stage 1 models (about 1.2B parameters) are not trained')
save(fig, 'p2_trainable_parameters')

# 3. Same-domain 5-fold cross-validation (Table 10)
ds = ['RWF-2000', 'RLVS', 'Hockey', 'SCFD', 'Movies']
acc = [95.70, 99.50, 98.90, 93.67, 100.0]; sd = [1.03, 0.27, 0.58, 1.63, 0.0]
n = ['2,000', '2,000', '1,000', '300', '201']
fig, ax = plt.subplots(figsize=(8.5, 4.0))
x = np.arange(5)
ax.bar(x, acc, color=BLUE, width=0.56, edgecolor='white', linewidth=2)
ax.errorbar(x, acc, yerr=sd, fmt='none', ecolor=INK, elinewidth=1.2, capsize=5)
for i in x:
    ax.text(i, acc[i] + sd[i] + 0.35, f'{acc[i]:.2f}', ha='center', fontsize=10, fontweight='bold')
ax.set_xticks(x, [f'{d}\n{c} clips' for d, c in zip(ds, n)]); ax.set_ylim(85, 102)
ax.set_ylabel('Accuracy (%)'); ax.yaxis.grid(True, color=GRID); ax.set_axisbelow(True); ax.tick_params(axis='x', length=0)
ax.set_title('Accuracy on five public datasets'); sub(ax, '5-fold cross-validation (clip-level folds), mean ± SD over folds')
save(fig, 'p3_five_datasets')

# 4. Cross-dataset transfer (Table 12)
tr = ['RWF-2000', 'Movies', 'Hockey', 'SCFD', 'RLVS']
M = np.array([[np.nan, 78.1, 70.8, 91.3, 87.9], [63.2, np.nan, 63.5, 67.3, 54.8], [60.2, 61.2, np.nan, 66.0, 79.3],
              [85.3, 97.0, 91.2, np.nan, 91.7], [82.3, 88.6, 52.0, 72.0, np.nan]])
from matplotlib.colors import ListedColormap, BoundaryNorm
cmap = ListedColormap(SEQ); norm = BoundaryNorm([50, 57, 64, 71, 78, 85, 92, 100], cmap.N)
fig, ax = plt.subplots(figsize=(7.2, 5.4))
im = ax.imshow(np.ma.masked_invalid(M), cmap=cmap, norm=norm)
for i in range(5):
    for j in range(5):
        if i == j:
            ax.add_patch(plt.Rectangle((j-.5, i-.5), 1, 1, color='#f3f3f3')); ax.text(j, i, '—', ha='center', va='center', color=INK2)
        else:
            v = M[i, j]; ax.text(j, i, f'{v:.1f}', ha='center', va='center', fontsize=11, color='white' if v >= 78 else INK)
ax.set_xticks(range(5), tr); ax.set_yticks(range(5), tr)
ax.set_xlabel('Test dataset (zero-shot)'); ax.set_ylabel('Training dataset')
for s in ax.spines.values(): s.set_visible(False)
ax.set_xticks(np.arange(-.5, 5), minor=True); ax.set_yticks(np.arange(-.5, 5), minor=True)
ax.grid(which='minor', color='white', linewidth=2); ax.tick_params(which='both', length=0)
cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.03); cb.set_label('Accuracy (%)'); cb.outline.set_visible(False)
ax.set_title('Cross-dataset transfer without adaptation'); sub(ax, 'Train on one dataset, test on another (threshold 0.5)')
save(fig, 'p4_cross_dataset_transfer')

# 5. Five-seed ablation (Table 16, best epoch / tuned threshold): change from the full model
ab = [('w/o person features', -2.70, 0.013), ('w/o skeleton encoder', -2.65, 0.004), ('w/o visual stream', -2.45, 0.002),
      ('w/o augmentation', -2.30, 0.001), ('w/o mixup', -1.30, 0.012), ('reduced model', -0.40, 0.327),
      ('w/o escalation transformer', -0.25, 0.611), ('w/o interaction', -0.25, 0.655), ('w/o motion disc.', -0.20, 0.621),
      ('w/o gating', 0.10, 0.825), ('w/o optical flow', 0.60, 0.248), ('w/o keypoints (crops kept)', 1.00, 0.089)]
fig, ax = plt.subplots(figsize=(8.5, 5.4))
y = np.arange(len(ab))[::-1]
for yi, (n_, d, p) in zip(y, ab):
    sig = p < 0.05
    c = (RED if d < 0 else BLUE) if sig else GRAY
    ax.barh(yi, d, color=c, height=0.62, edgecolor='white', linewidth=2)
    ax.text(d + (0.06 if d >= 0 else -0.06), yi, f'{d:+.2f}  (p = {p:.3f})', va='center',
            ha='left' if d >= 0 else 'right', fontsize=9, color=INK)
ax.axvline(0, color=INK2, lw=1)
ax.set_yticks(y, [a[0] for a in ab]); ax.set_xlim(-4.3, 2.6); ax.tick_params(axis='y', length=0)
ax.set_xlabel('Change in accuracy vs. full model (points)'); ax.xaxis.grid(True, color=GRID); ax.set_axisbelow(True)
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color=RED, label='significant drop (p < 0.05)'), Patch(color=GRAY, label='not significant')],
          loc='upper right', frameon=False, fontsize=9)
ax.set_title('What matters: five-seed ablation on RWF-2000'); sub(ax, 'Mean paired difference over seeds 42–46; two-sided paired t-test')
save(fig, 'p5_ablation_five_seeds')

# 6. Measured inference time per 5-s clip (Table 4)
comp = [('Optical flow (CPU)', 2107), ('YOLOv8x-Pose + YOLOv8x', 750), ('Video decoding', 706), ('CLIP person crops', 629),
        ('VideoMAE-Huge', 140), ('Other', 50), ('CLIP semantic scores', 47), ('Stage 2 (8 MC-dropout passes)', 23.9),
        ('Skeleton + interaction features', 22)]
fig, ax = plt.subplots(figsize=(8.5, 4.4))
y = np.arange(len(comp))[::-1]
for yi, (n_, v) in zip(y, comp):
    c = BLUE if 'Stage 2' in n_ else GRAY
    ax.barh(yi, v, color=c, height=0.62, edgecolor='white', linewidth=2)
    ax.text(v + 25, yi, f'{v:,.0f} ms' if v >= 30 else f'{v} ms', va='center', fontsize=10)
ax.set_yticks(y, [c[0] for c in comp]); ax.set_xlim(0, 2500); ax.tick_params(axis='y', length=0)
ax.set_xlabel('Time per clip (ms), RTX 4090'); ax.xaxis.grid(True, color=GRID); ax.set_axisbelow(True)
ax.set_title('Where the time goes: 4.5 s end to end per 5-s clip'); sub(ax, 'The trainable Stage 2 model takes 0.5% of the time; Stage 1 feature extraction dominates')
save(fig, 'p6_inference_time')

# 7. Robustness (Table 19)
cond = ['Unmodified', 'Low light,\nmoderate', 'Low light,\nsevere', 'Occlusion\n15%', 'Occlusion\n30%']
a = [93.35, 92.65, 84.35, 90.55, 87.45]; s = [0.58, 0.95, 1.78, 1.25, 1.34]
fig, ax = plt.subplots(figsize=(8.5, 3.8))
x = np.arange(5)
ax.bar(x, a, color=[BLUE] + [ORANGE] * 4, width=0.56, edgecolor='white', linewidth=2)
ax.errorbar(x, a, yerr=s, fmt='none', ecolor=INK, elinewidth=1.2, capsize=5)
for i in x:
    ax.text(i, a[i] + s[i] + 0.4, f'{a[i]:.2f}', ha='center', fontsize=10, fontweight='bold')
ax.set_xticks(x, cond); ax.set_ylim(75, 97); ax.set_ylabel('Accuracy (%)'); ax.tick_params(axis='x', length=0)
ax.yaxis.grid(True, color=GRID); ax.set_axisbelow(True)
ax.set_title('Robustness: degraded test videos, no retraining')
sub(ax, 'RWF-2000 test split re-processed through the full pipeline; mean ± SD over five models')
save(fig, 'p7_robustness')

# 8. Confusion matrix, RWF-2000 standard split (Table 5)
cm = np.array([[185, 15], [9, 191]])
fig, ax = plt.subplots(figsize=(4.8, 4.2))
ax.imshow(cm, cmap=ListedColormap(['#eef5fe', '#cce3fd', '#257de0']), norm=BoundaryNorm([0, 50, 150, 400], 3))
lab = [['True negatives', 'False positives'], ['False negatives', 'True positives']]
for i in range(2):
    for j in range(2):
        c = 'white' if cm[i, j] > 150 else INK
        ax.text(j, i - 0.08, str(cm[i, j]), ha='center', va='center', fontsize=20, fontweight='bold', color=c)
        ax.text(j, i + 0.2, lab[i][j], ha='center', va='center', fontsize=9, color=c)
ax.set_xticks([0, 1], ['No fight', 'Fight']); ax.set_yticks([0, 1], ['No fight', 'Fight'])
ax.set_xlabel('Predicted'); ax.set_ylabel('Actual')
for sp in ax.spines.values(): sp.set_visible(False)
ax.tick_params(length=0)
ax.set_title('RWF-2000 test split (400 clips)'); sub(ax, 'Accuracy 94.00% · precision 92.72% · recall 95.50%')
save(fig, 'p8_confusion_matrix')
print('charts written to', OUT)
