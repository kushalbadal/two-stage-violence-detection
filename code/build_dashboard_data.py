#!/usr/bin/env python3
"""Write dashboard/data.js: per-clip outputs of the trained model on the 400 RWF-2000 test
clips (from clips.json, written by scan_clips.py). The results tables shown in the dashboard
are copied from the manuscript and are written directly in dashboard/index.html.

usage: python build_dashboard_data.py clips.json ../dashboard/data.js
"""
import json, sys

R = json.load(open(sys.argv[1]))
clips = [dict(id=r['clip'].split('_', 1)[1], y=r['label'], p=round(r['prob'], 4),
              g=[round(x, 3) for x in r['gate']], e=[round(x, 3) for x in r['esc']],
              n=round(sum(min(x, 8) for x in r['n_persons']) / len(r['n_persons']), 1)) for r in R]
open(sys.argv[2], 'w').write('// Model output on the 400 RWF-2000 test clips (single deterministic pass)\n'
                             'window.CLIPS = ' + json.dumps(clips, separators=(',', ':')) + ';\n')
print(len(clips), 'clips')
