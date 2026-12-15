"""What the app's live check (FaceCheck) says at each head angle.

  python tools/bench/check_calib.py <ids file> [--n 12] [--conds "0,0 15,0 0,-20"]

Turns straight-on clips to other angles (face_turn.py) and runs lipread.app.FaceCheck
over each turned clip as the app does (every 5th frame, fresh history per clip).
Prints, per angle, the median of the two ratios FaceCheck judges the angle on
(turn = |nose x - eye middle x| / eye distance, tilt = (mouth y - nose y) /
(nose y - eye y)), the spread of the per-clip medians, and how often each message
is shown.
"""
import collections
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", ".."))
os.chdir(os.path.join(HERE, "..", ".."))
import turn_face as T  # noqa: E402
from lipread import app as APP  # noqa: E402

ids = [l.strip() for l in open(sys.argv[1]) if l.strip()]
n = int(sys.argv[sys.argv.index("--n") + 1]) if "--n" in sys.argv else 12
ids = ids[::max(1, len(ids) // n)][:n]
conds = [tuple(int(v) for v in c.split(",")) for c in sys.argv[sys.argv.index("--conds") + 1].split()] \
    if "--conds" in sys.argv else [(0, 0), (15, 0), (25, 0), (30, 0), (45, 0), (-15, 0), (-30, 0),
         (0, 10), (0, 20), (0, -10), (0, -15), (0, -20), (0, -35), (30, 20)]
check = APP.FaceCheck()
clip_med = {c: [] for c in conds}
msgs = {c: collections.Counter() for c in conds}
for cid in ids:
    t = T.Turner(T.read_app_frames(f"data/ds/webcam/{cid}.mkv"))
    for c in conds:
        fr = t.render(*c) if c != (0, 0) else t.frames
        check.reset()
        vals = []
        for f in fr[::5]:
            bgr = cv2.cvtColor(f, cv2.COLOR_GRAY2BGR)
            m = check.measure(bgr)
            if m is not None:
                vals.append(m[:2])
            msgs[c][check(bgr)[1].split(" - ")[0]] += 1
        if vals:
            clip_med[c].append(np.median(vals, 0))
    print(cid, "done", flush=True)
for c in conds:
    v = np.array(clip_med[c])
    tot = sum(msgs[c].values())
    shown = ", ".join(f"{k} {100 * k_n / tot:.0f}%" for k, k_n in msgs[c].most_common())
    print(f"yaw,pitch {c[0]:+3d},{c[1]:+3d}: turn {np.median(v[:, 0]):.2f} ({v[:, 0].min():.2f}-{v[:, 0].max():.2f}), "
          f"tilt {np.median(v[:, 1]):.2f} ({v[:, 1].min():.2f}-{v[:, 1].max():.2f}) | {shown}")
