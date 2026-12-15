"""Does finding the face while recording (lipread.app.LiveFaces) read as well as finding
it in the written clip afterwards (the reader's own way)?

  python tools/bench/live_faces_check.py

For the test clips of persons A and B: the gray frames are written as the app writes
them, then read once with the face points found by LiveFaces on the frames themselves
and once by the reader from the file. Prints words wrong for both, how many frames got
the same points, and the time saved.
"""
import os
import sys
import tempfile
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)
os.chdir(ROOT)
import torch  # noqa: E402
from lib import norm, edit_distance  # noqa: E402
import turn_face as T  # noqa: E402
from lipread import app as APP  # noqa: E402

torch.set_num_threads(4)
from lipread.recognizer import Recognizer  # noqa: E402

rec = Recognizer()
faces = APP.LiveFaces()
ids = [l.strip() for f in ("data/bench/A_test.ids", "data/bench/B_test.ids") for l in open(f) if l.strip()]
tmp = os.path.join(tempfile.mkdtemp(), "c.mp4")
err = {"file": 0, "live": 0}
n = same = total = 0
t_file, t_live = [], []
for c in ids:
    frames = T.read_app_frames(f"data/ds/webcam/{c}.mkv")
    APP.write_clip(frames, tmp)
    keys = [faces.add(f) for f in frames]
    lms, _ = faces.take(keys, timeout=60)
    file_lms = rec.pipe.landmarks_detector(tmp)
    for a, b in zip(lms or [], file_lms):
        total += 1
        same += a is not None and b is not None and np.abs(a - b).max() <= 1
    ref = norm(open(f"data/ds/webcam/{c}.txt", encoding="utf-8").read())
    t0 = time.time()
    h_file = rec.transcribe(tmp, use_phrases=False)[0]
    t_file.append(time.time() - t0)
    t0 = time.time()
    h_live = rec.transcribe(tmp, use_phrases=False, landmarks=lms)[0]
    t_live.append(time.time() - t0)
    err["file"] += edit_distance(ref, norm(h_file))
    err["live"] += edit_distance(ref, norm(h_live))
    n += len(ref)
    if h_file != h_live:
        print(f"{c}: file '{h_file}' | live '{h_live}'", flush=True)
print(f"words wrong: found in the file {100 * err['file'] / n:.1f}%, found while recording {100 * err['live'] / n:.1f}%; "
      f"frames with the same points (+-1 px) {100 * same / max(total, 1):.0f}%; "
      f"reading time {np.mean(t_file):.2f} s -> {np.mean(t_live):.2f} s")
