"""Show a recorded face from another angle (simulated off-camera speaking).

  python tools/bench/turn_face.py picture <video> <out.png> [--angles "0,0 30,0 0,-25"]
  python tools/bench/turn_face.py angles  <video> [<video> ...]

Nobody here recorded people from the side, so off-camera speaking is simulated from
the straight-on recordings with face_turn.py: the 3D face mesh of every frame is turned
by a yaw (camera to the side) and a pitch (camera above / below) and the picture warped
to it. Points around the face move with the head; the picture border stays put, so the
background stretches. The lips, teeth and their motion are the person's real pixels,
only seen from a new angle; what a real side view would show that the front view never
saw (the far side of the lips at large angles) is missing, so large angles in this
simulation may be easier than real ones.

Angles (renderer setting): yaw > 0 = the camera is to the person's left; pitch > 0 =
the camera is above the face, < 0 below. MediaPipe measures the turned clips at about
0.7 x the yaw setting and 0.9 x the pitch setting (tools/bench/angle_check.py).
"""
import argparse
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, ROOT)
from lipread.face_turn import *  # noqa: E402,F401,F403
from lipread.face_turn import _control_points  # noqa: E402,F401


def read_app_frames(path, f0=None, f1=None):
    """Video -> gray frames re-timed to 25 fps (what the app records)."""
    from lipread import app as APP
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    frames, k = [], 0
    while True:
        ok, img = cap.read()
        if not ok:
            break
        t = k / fps
        if (f0 is None or t >= f0 / 25.0) and (f1 is None or t <= f1 / 25.0):
            frames.append((t, cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)))
        k += 1
    return APP.retime_to_fps(frames)


def picture(video, out, angles):
    frames = read_app_frames(video)
    t = Turner(frames)
    mid = len(frames) // 2
    tiles = []
    for y, p in angles:
        im = t.render(y, p)[mid] if (y or p) else frames[mid]
        P = t.lms[mid]
        x0, x1 = int(P[:, 0].min()), int(P[:, 0].max())
        y0, y1 = int(P[:, 1].min()), int(P[:, 1].max())
        m = (x1 - x0) // 2
        crop = im[max(0, y0 - m):y1 + m, max(0, x0 - m):x1 + m]
        crop = cv2.resize(crop, (300, int(300 * crop.shape[0] / max(crop.shape[1], 1))))
        crop = cv2.cvtColor(crop, cv2.COLOR_GRAY2BGR)
        cv2.putText(crop, f"yaw {y} pitch {p}", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        tiles.append(crop)
    hmin = min(c.shape[0] for c in tiles)
    cv2.imwrite(out, np.hstack([c[:hmin] for c in tiles]))
    print("wrote", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["picture", "angles"])
    ap.add_argument("args", nargs="+")
    ap.add_argument("--angles", default="0,0 20,0 40,0 60,0 0,25 0,-25")
    a = ap.parse_args()
    if a.cmd == "picture":
        angs = [tuple(int(v) for v in s.split(",")) for s in a.angles.split()]
        picture(a.args[0], a.args[1], angs)
    else:
        for v in a.args:
            frames = read_app_frames(v)
            ang = Turner(frames).angles()
            print(f"{os.path.basename(v)}: yaw {np.median(ang[:, 0]):+.1f}  pitch {np.median(ang[:, 1]):+.1f}")


if __name__ == "__main__":
    main()
