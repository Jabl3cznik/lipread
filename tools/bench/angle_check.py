"""Head angles: in the real recordings, and on turned (simulated) clips.

  python tools/bench/angle_check.py real <ids file> [<ids file> ...]
  python tools/bench/angle_check.py turned <ids file> [--n 4]

real:   median yaw / pitch of every clip (data/ds/webcam/<id>.mkv) -> data/bench/real_angles.json
turned: renders clips at known angles and measures them again: does the measured
        change match the intended one?
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", ".."))
os.chdir(os.path.join(HERE, "..", ".."))
import turn_face as T  # noqa: E402


def ids_of(files):
    return [l.strip() for f in files for l in open(f) if l.strip()]


def median_angles(frames):
    lms = T.landmarks(frames)
    a = np.array([T.head_angles(P) for P in lms if P is not None])
    found = sum(P is not None for P in lms) / len(lms)
    return np.median(a[:, 0]), np.median(a[:, 1]), found


if sys.argv[1] == "real":
    out = {}
    for cid in ids_of(sys.argv[2:]):
        y, p, f = median_angles(T.read_app_frames(f"data/ds/webcam/{cid}.mkv"))
        out[cid] = (float(y), float(p))
        print(f"{cid}: yaw {y:+.1f} pitch {p:+.1f}", flush=True)
    json.dump(out, open("data/bench/real_angles.json", "w"))
    for pre in sorted({c.split("_")[0] for c in out}):
        v = np.array([out[c] for c in out if c.startswith(pre)])
        print(f"{pre}: yaw median {np.median(v[:, 0]):+.1f} (5-95%: {np.percentile(v[:, 0], 5):+.1f} .. "
              f"{np.percentile(v[:, 0], 95):+.1f}), pitch median {np.median(v[:, 1]):+.1f} "
              f"(5-95%: {np.percentile(v[:, 1], 5):+.1f} .. {np.percentile(v[:, 1], 95):+.1f})")
else:
    n = int(sys.argv[sys.argv.index("--n") + 1]) if "--n" in sys.argv else 4
    ids = ids_of([sys.argv[2]])[:n]
    rows = {}
    for cid in ids:
        t = T.Turner(T.read_app_frames(f"data/ds/webcam/{cid}.mkv"))
        y0, p0, _ = median_angles(t.frames)
        for ang in [(15, 0), (30, 0), (45, 0), (60, 0), (-30, 0), (0, 20), (0, -20), (30, 20)]:
            y, p, f = median_angles(t.render(*ang))
            rows.setdefault(ang, []).append((y - y0, p - p0, f))
            print(cid, ang, f"measured change yaw {y - y0:+.1f} pitch {p - p0:+.1f}, face found {100 * f:.0f}%", flush=True)
    print("intended -> measured (mean over clips)")
    for ang, v in rows.items():
        v = np.array(v)
        print(f"  yaw {ang[0]:+3d} pitch {ang[1]:+3d} -> yaw {v[:, 0].mean():+.1f} pitch {v[:, 1].mean():+.1f}  "
              f"(face found in {100 * v[:, 2].mean():.0f}% of frames)")
