"""Per-frame YOLOv8x-Pose on the demo clips (display overlays and face blurring only).

usage: python pose_all.py <pose.json> <clip1,clip2,...> <clips.json> <yolov8x-pose.pt>
"""
import json, sys, numpy as np, cv2
from pathlib import Path
from ultralytics import YOLO
CLIPS = sys.argv[2].split(',')
R = {r['clip']: r for r in json.load(open(sys.argv[3]))}
m = YOLO(sys.argv[4])
out = {}
for c in CLIPS:
    cap = cv2.VideoCapture(R[c]['video']); fr = []
    while True:
        ok, f = cap.read()
        if not ok: break
        r = m.predict(f, conf=0.15, iou=0.5, verbose=False, device=0, max_det=20)[0]
        b = r.boxes.xyxy.cpu().numpy() if r.boxes is not None else np.zeros((0,4))
        s = r.boxes.conf.cpu().numpy() if r.boxes is not None else np.zeros(0)
        k = r.keypoints.data.cpu().numpy() if r.keypoints is not None else np.zeros((0,17,3))
        fr.append(dict(b=b.round(1).tolist(), s=s.round(3).tolist(), k=k.round(2).tolist()))
    out[c] = fr; print(c, len(fr))
json.dump(out, open(sys.argv[1], 'w'))
