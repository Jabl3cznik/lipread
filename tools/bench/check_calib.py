"""What the app's live check (FaceCheck) sees at each head angle.

  python tools/bench/check_calib.py <ids file> [--n 6]

For turned versions of straight-on clips, the two ratios the face detector's keypoints
give: turn = |nose x - eye middle x| / eye distance (FaceCheck warns above 0.25) and
tilt = (mouth y - nose y) / (nose y - eye y) (camera above / below; not checked yet).
"""
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", ".."))
os.chdir(os.path.join(HERE, "..", ".."))
import mediapipe as mp  # noqa: E402
import turn_face as T  # noqa: E402

det = mp.solutions.face_detection.FaceDetection(model_selection=0, min_detection_confidence=0.5)


def ratios(gray):
    r = det.process(cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB))
    if not r.detections:
        return None
    kp = r.detections[0].location_data.relative_keypoints
    eye_mid_x, eye_y = (kp[0].x + kp[1].x) / 2, (kp[0].y + kp[1].y) / 2
    turn = abs(kp[2].x - eye_mid_x) / (abs(kp[0].x - kp[1].x) or 1e-6)
    tilt = (kp[3].y - kp[2].y) / ((kp[2].y - eye_y) or 1e-6)
    return turn, tilt


ids = [l.strip() for l in open(sys.argv[1]) if l.strip()]
n = int(sys.argv[sys.argv.index("--n") + 1]) if "--n" in sys.argv else 6
ids = ids[::max(1, len(ids) // n)][:n]
conds = [(0, 0), (15, 0), (30, 0), (45, 0), (-30, 0), (0, 20), (0, -20), (0, -35), (30, 20), (0, 10), (0, -10)]
res = {c: [] for c in conds}
for cid in ids:
    t = T.Turner(T.read_app_frames(f"data/ds/webcam/{cid}.mkv"))
    for c in conds:
        fr = t.render(*c)[::5]
        v = [ratios(f) for f in fr]
        res[c] += [x if x is not None else (np.nan, np.nan) for x in v]
    print(cid, "done", flush=True)
for c, v in res.items():
    v = np.array(v, float)
    print(f"yaw,pitch {c[0]:+3d},{c[1]:+3d}: turn {np.nanmedian(v[:, 0]):.2f} (warned {100 * np.nanmean(v[:, 0] > 0.25):.0f}%), "
          f"tilt {np.nanmedian(v[:, 1]):.2f} (10-90%: {np.nanpercentile(v[:, 1], 10):.2f}-{np.nanpercentile(v[:, 1], 90):.2f}), "
          f"no face {100 * np.isnan(v[:, 0]).mean():.0f}%")
