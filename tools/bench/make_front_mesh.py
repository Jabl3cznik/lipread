"""Average straight-on face mesh (turn_face.front_reference), from straight-on clips.

  python tools/bench/make_front_mesh.py <ids file> [--n 40]

Each clip's median mesh is centred and scaled on the still face points, the meshes are
aligned to each other (rotation only) and averaged. The average keeps the mean
orientation of these straight-on recordings - the pose the lip reader is known to read
well - which is what turn_face.Turner.frontalize turns a face back to.
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", ".."))
os.chdir(os.path.join(HERE, "..", ".."))
import turn_face as T  # noqa: E402

ids = [l.strip() for l in open(sys.argv[1]) if l.strip()]
n = int(sys.argv[sys.argv.index("--n") + 1]) if "--n" in sys.argv else 40
ids = ids[::max(1, len(ids) // n)][:n]
meshes = []
for c in ids:
    fr = T.read_app_frames(f"data/ds/webcam/{c}.mkv")
    lms = T.fill_missing(T.landmarks(fr[::3]))
    meshes.append(T.normalized(np.median(lms, 0)))
# align to the first, average, re-align to the average (rotation only)
ref = meshes[0]
for _ in range(3):
    al = [m @ T.kabsch(m[T.RIGID], ref[T.RIGID]).T for m in meshes]
    ref = T.normalized(np.mean(al, 0))
# keep the mean orientation of the clips (not the first clip's)
mean_R = np.mean([T.kabsch(ref[T.RIGID], m[T.RIGID]) for m in meshes], 0)
U, _, Vt = np.linalg.svd(mean_R)
ref = T.normalized(ref @ (U @ Vt).T)
y, p = T.head_angles(ref)
np.save(T.FRONT_FILE, ref.astype(np.float32))
print(f"saved {T.FRONT_FILE} from {len(meshes)} clips; head angles of the average: yaw {y:+.1f} pitch {p:+.1f}")
