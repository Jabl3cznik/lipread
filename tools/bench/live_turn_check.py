"""Does the turn angle measured while recording (lipread.app.LiveFaces: face mesh on every
5th camera frame) give the same turn decision as the reader's own check on the written
clip (recognizer.to_front)?

  python tools/bench/live_turn_check.py

Person A and B's 69 test clips (data/cache/speed_clips, made by fast_check.py files) and
person A's clips turned to 0/30/45 deg and 20 deg up/down (data/bench/angle_clips): the
frames are written as the app writes them, the file is checked as the reader does, and
the frames themselves get the live measurement. Prints the angle differences and how
many decisions (turned >= 25 deg or not) differ.
"""
import os, sys, tempfile
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..")))
os.chdir(os.path.abspath(os.path.join(HERE, "..", "..")))
import numpy as np, cv2
from lipread import recognizer as R, face_turn as F
from lipread import app as APP

live = F.new_face_mesh()


def live_yaw(frames):  # as LiveFaces: its own face mesh, every 5th frame
    return R.turn_angle(F.landmarks(frames[::5], live))


files = [os.path.join("data/cache/speed_clips", c) for c in sorted(os.listdir("data/cache/speed_clips"))]
for d in ("A_0_0", "A_30_0", "A_45_0", "A_0_20", "A_0_-20"):
    dd = f"data/bench/angle_clips/{d}"
    files += [os.path.join(dd, c) for c in sorted(os.listdir(dd)) if "_w" not in c and c.endswith(".mp4")]
diffs, flips, rows = [], 0, []
for p in files:
    frames = [cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in R.read_frames(p)]
    fd, tmp = tempfile.mkstemp(suffix=".mp4"); os.close(fd)
    APP.write_clip(frames, tmp)
    _, t2, fy = R.to_front(tmp, R.read_frames(tmp)); t2 and os.remove(t2); os.remove(tmp)
    ly = live_yaw(frames)
    if ly is None:
        print("no live face", p); continue
    diffs.append(abs(ly - fy)); rows.append((p, ly, fy))
    if (abs(ly) >= 25) != (abs(fy) >= 25):
        flips += 1; print("FLIP", p, ly, fy)
print(f"{len(rows)} clips; |live - file| mean {np.mean(diffs):.2f}, max {np.max(diffs):.2f}; decisions differ: {flips}")
near = sorted(rows, key=lambda r: abs(abs(r[2]) - 25))[:6]
for p, ly, fy in near: print(f"  near 25: {p} live {ly:.2f} file {fy:.2f}")
