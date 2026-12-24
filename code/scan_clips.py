"""Run the trained standard-split model on all 400 RWF-2000 test clips (stored Stage 1
features) and write per-clip results for the demo video and the dashboard.

usage: python scan_clips.py <project_root> <checkpoint.pth> <clips.json>
  <project_root> holds dataset/RWF-2000 and the Stage 1 / Stage 2 feature folders
  pipeline_out/s1/val and pipeline_out/s2/val (as written by the code repository).
"""
import sys, json
from pathlib import Path
import numpy as np
import torch, torch.nn.functional as F
import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent))
from model_def import build_model, make_batch, find_video

CVPR, CKPT, out = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
dev = 'cuda'
model, vd = build_model(CKPT, dev)
res = []
for fp in sorted((CVPR / 'pipeline_out/s2/val').glob('*.npz')):
    d = np.load(fp, allow_pickle=True)
    b, label, nl = make_batch(d, vd, 32, 8, dev)
    with torch.no_grad():
        lo, es, g = model(b)
    p = F.softmax(lo, -1)[0, 1].item()
    vp = find_video(str(CVPR / 'dataset/RWF-2000'), fp.stem)
    cap = cv2.VideoCapture(str(vp))
    w, h, fps, nf = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                     cap.get(cv2.CAP_PROP_FPS), int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
    cap.release()
    s1 = np.load(CVPR / 'pipeline_out/s1/val' / fp.name, allow_pickle=True)
    res.append(dict(clip=fp.stem, label=label, prob=p, pred=int(p >= 0.5),
                    esc=[round(float(x), 4) for x in es[0].cpu().numpy()[:nl]],
                    gate=[round(float(x), 4) for x in g[0].cpu().numpy()],
                    n_persons=[int(x) for x in d['n_persons']],
                    frame_indices=[int(x) for x in s1['frame_indices']],
                    video=str(vp), w=w, h=h, fps=fps, nframes=nf))
acc = np.mean([r['pred'] == r['label'] for r in res])
print('clips', len(res), 'acc@0.5 single pass', acc)
from collections import Counter
print(Counter((r['w'], r['h']) for r in res).most_common(5), Counter(round(r['fps']) for r in res))
out.write_text(json.dumps(res))
