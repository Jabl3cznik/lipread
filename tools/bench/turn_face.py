"""Show a recorded face from another angle, and measure head angles.

  python tools/bench/turn_face.py picture <video> <out.png> [--angles "0,0 30,0 0,-25"]
  python tools/bench/turn_face.py angles  <video> [<video> ...]

Nobody here recorded people from the side, so off-camera speaking is simulated from
the straight-on recordings: MediaPipe's 3D face mesh (468 points, with depth) is
found in every frame, turned in 3D by a yaw (camera to the side) and a pitch (camera
above / below), and the picture is warped triangle by triangle to the turned mesh,
nearest surface on top (the far cheek shrinks, the nose covers it). Points around
the face move with the head; the picture border stays put, so the background
stretches. The lips, teeth and their motion are the person's real pixels, only seen
from a new angle; what a real side view would show that the front view never saw
(the far side of the lips at large angles) is missing here, so large angles in this
simulation are, if anything, easier than real ones.

Angles: yaw > 0 = the camera is to the person's left (the face turns to the camera's
right side); pitch > 0 = the camera is above the face (looking down on it), < 0 below.
"""
import argparse
import os
import sys

import cv2
import numpy as np
from scipy.spatial import Delaunay

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, ROOT)

_MESH = None
CULL = False  # drop face triangles that turned away (leaves a jagged far cheek edge)
OVAL = None


def face_mesh():
    global _MESH, OVAL
    if _MESH is None:
        import mediapipe as mp
        fm = mp.solutions.face_mesh
        _MESH = fm.FaceMesh(static_image_mode=False, max_num_faces=1, refine_landmarks=False,
                            min_detection_confidence=0.5, min_tracking_confidence=0.5)
        # face outline in drawing order
        edges = list(fm.FACEMESH_FACE_OVAL)
        nxt = dict(edges)
        start = edges[0][0]
        OVAL, k = [start], nxt[start]
        while k != start:
            OVAL.append(k)
            k = nxt[k]
    return _MESH


def landmarks(frames):
    """(T, 468, 3) points in pixels (z in the same scale, smaller = nearer), None where
    no face was found."""
    mesh = face_mesh()
    out = []
    for im in frames:
        rgb = cv2.cvtColor(im, cv2.COLOR_GRAY2RGB) if im.ndim == 2 else cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
        h, w = im.shape[:2]
        r = mesh.process(rgb)
        if not r.multi_face_landmarks:
            out.append(None)
            continue
        out.append(np.array([(p.x * w, p.y * h, p.z * w) for p in r.multi_face_landmarks[0].landmark]))
    return out


def fill_missing(lms):
    idx = [i for i, l in enumerate(lms) if l is not None]
    if not idx:
        return None
    out = []
    for i in range(len(lms)):
        j = min(idx, key=lambda k: abs(k - i))
        out.append(lms[i] if lms[i] is not None else lms[j])
    return np.stack(out)


def head_angles(P):
    """Yaw and pitch (degrees) of one face from its 3D mesh: the direction the face
    plane points (eye corners 33/263, forehead 10, chin 152)."""
    x = P[263] - P[33]
    y = P[152] - P[10]
    n = np.cross(y, x)  # points out of the face, towards the camera when facing it
    n /= np.linalg.norm(n)
    yaw = np.degrees(np.arctan2(n[0], -n[2]))
    pitch = np.degrees(np.arctan2(n[1], -n[2]))
    return yaw, pitch


def rot(yaw, pitch):
    a, b = np.radians(yaw), np.radians(pitch)
    Ry = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    Rx = np.array([[1, 0, 0], [0, np.cos(b), -np.sin(b)], [0, np.sin(b), np.cos(b)]])
    return Rx @ Ry


def _control_points(P, h, w):
    """Mesh + two rings around the face outline (move with the head) + the picture
    border (stays). Returns points (N,3) and how many of them move."""
    c = P.mean(0)
    oval = P[OVAL]
    r1 = c + 1.3 * (oval - c)
    r2 = c + 1.9 * (oval - c)
    r1[:, 2] = oval[:, 2]
    r2[:, 2] = oval[:, 2]
    xs, ys = np.linspace(0, w - 1, 6), np.linspace(0, h - 1, 5)
    border = [(x, 0) for x in xs] + [(x, h - 1) for x in xs] + [(0, y) for y in ys[1:-1]] + [(w - 1, y) for y in ys[1:-1]]
    border = np.array([(x, y, 0.0) for x, y in border])
    moving = np.vstack([P, r1, r2])
    return np.vstack([moving, border]), len(moving)


INNER_LIPS = [78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 415, 310, 311, 312, 13, 82, 81, 80, 191]
EYE_L = [263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466]
EYE_R = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
_TESS = None


def face_triangles():
    """The face surface as MediaPipe draws it (its triangle mesh), with the mouth and
    eye openings filled."""
    global _TESS
    if _TESS is None:
        import mediapipe as mp
        nb = {}
        for a, b in mp.solutions.face_mesh.FACEMESH_TESSELATION:
            nb.setdefault(a, set()).add(b)
            nb.setdefault(b, set()).add(a)
        tris = set()
        for a in nb:
            for b in nb[a]:
                for c in nb[a] & nb[b]:
                    tris.add(tuple(sorted((a, b, c))))
        for loop in (INNER_LIPS, EYE_L, EYE_R):
            for i in range(1, len(loop) - 1):
                tris.add(tuple(sorted((loop[0], loop[i], loop[i + 1]))))
        _TESS = np.array(sorted(tris))
    return _TESS


def triangles(pts):
    """Face surface + a triangulated band from the face outline out to the picture border."""
    face = face_triangles()
    n_face = 468
    band_idx = np.r_[np.array(OVAL), np.arange(n_face, len(pts))]
    d = Delaunay(pts[band_idx, :2]).simplices
    band = band_idx[d]
    poly = pts[OVAL, :2].astype(np.float32)
    cen = pts[band, :2].mean(1)
    outside = np.array([cv2.pointPolygonTest(poly, (float(x), float(y)), False) < 0 for x, y in cen])
    return np.vstack([face, band[outside]])


class Turner:
    """Renders one clip at any angle (the mesh is found once)."""

    def __init__(self, frames):
        self.frames = frames
        lms = fill_missing(landmarks(frames))
        if lms is None:
            raise ValueError("no face found")
        # depth is noisy frame to frame; smooth it (only the depth, so lip motion stays exact)
        z = lms[:, :, 2].copy()
        k = 2
        for t in range(len(lms)):
            lms[t, :, 2] = z[max(0, t - k):t + k + 1].mean(0)
        self.lms = lms
        # only the area around the face changes: warp that part (4x less work)
        H, W = frames[0].shape[:2]
        c = lms[:, :, :2].mean(1)
        r = np.abs(lms[:, :, :2] - c[:, None]).max(1).max(0) * 2.3
        self.x0, self.y0 = np.maximum(c.min(0) - r, 0).astype(int)
        self.x1, self.y1 = np.minimum(c.max(0) + r, [W, H]).astype(int)
        pts, self.n_moving = _control_points(lms[0] - [self.x0, self.y0, 0], self.y1 - self.y0, self.x1 - self.x0)
        self.tri = triangles(pts)

    def angles(self):
        return np.array([head_angles(P) for P in self.lms])

    def render(self, yaw, pitch):
        if yaw == 0 and pitch == 0:
            return [f.copy() for f in self.frames]
        return self.render_matrix(rot(yaw, pitch))

    def to_front(self, ref=None):
        """Rotation that turns this clip's face to look straight at the camera, found by
        fitting the still parts of the face (forehead, nose, eye corners, cheekbones; not
        the mouth or jaw, which move with speech) to an average straight-on face."""
        ref = front_reference() if ref is None else ref
        med = np.median(self.lms, 0)
        return kabsch(med[RIGID], ref[RIGID])

    def frontalize(self, ref=None):
        R = self.to_front(ref)
        return self.render_matrix(R), R

    def render_matrix(self, R):
        out = []
        x0, y0, x1, y1 = self.x0, self.y0, self.x1, self.y1
        for im, P in zip(self.frames, self.lms):
            sub = im[y0:y1, x0:x1]
            Q = P - [x0, y0, 0]
            pts, nm = _control_points(Q, *sub.shape[:2])
            cq = Q.mean(0)
            dst = pts.copy()
            dst[:nm] = (pts[:nm] - cq) @ R.T + cq
            o = im.copy()
            o[y0:y1, x0:x1] = warp(sub, pts[:, :2], dst[:, :2], dst[:, 2], self.tri)
            out.append(o)
        return out


# still points of the face: forehead, nose bridge and tip, eye corners, cheekbones, temples
RIGID = [10, 151, 9, 8, 168, 6, 197, 195, 5, 4, 1, 33, 133, 263, 362, 234, 454, 127, 356,
         70, 300, 105, 334, 107, 336, 116, 345, 123, 352, 21, 251, 54, 284]
FRONT_FILE = os.path.join(ROOT, "pipelines", "detectors", "mediapipe", "front_face_mesh.npy")
_FRONT = None


def normalized(P):
    Q = P - P[RIGID].mean(0)
    return Q / np.sqrt((Q[RIGID] ** 2).sum(1).mean())


def front_reference():
    global _FRONT
    if _FRONT is None:
        _FRONT = np.load(FRONT_FILE)
    return _FRONT


def kabsch(A, B):
    """Rotation R (3x3) that best maps point set A onto B (after centring and scaling)."""
    A = normalized_set(A)
    B = normalized_set(B)
    U, _, Vt = np.linalg.svd(A.T @ B)
    d = np.sign(np.linalg.det(U @ Vt))
    D = np.diag([1, 1, d])
    return (U @ D @ Vt).T


def normalized_set(X):
    X = X - X.mean(0)
    return X / np.sqrt((X ** 2).sum(1).mean())


def warp(im, src, dst, depth, tri):
    """Piecewise-affine warp, triangles drawn far to near (painter's order)."""
    h, w = im.shape[:2]
    S, D = src[tri], dst[tri]  # (K,3,2)
    # skip triangles that turned their back to the camera (orientation flipped)
    def area(T):
        return (T[:, 1, 0] - T[:, 0, 0]) * (T[:, 2, 1] - T[:, 0, 1]) - (T[:, 2, 0] - T[:, 0, 0]) * (T[:, 1, 1] - T[:, 0, 1])
    front = np.sign(area(S)) == np.sign(area(D))
    on_face = (tri < 468).all(1)
    # background layer first (rings + border, never culled: they fill what the turned
    # face uncovers), then the face, far to near, without the triangles facing away
    order = [k for k in range(len(tri)) if not on_face[k]] + \
            [k for k in np.argsort(-depth[tri].mean(1)) if on_face[k] and (front[k] or not CULL)]
    label = np.zeros((h, w), np.int32)
    for k in order:
        cv2.fillConvexPoly(label, np.round(D[k]).astype(np.int32), int(k) + 1)
    # inverse affine (dst -> src) of every triangle
    A = np.concatenate([D, np.ones((len(tri), 3, 1))], 2)  # (K,3,3)
    M = np.linalg.solve(A + 1e-9 * np.eye(3), S)  # (K,3,2): [x y 1] @ M = src
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    lab = label - 1
    ok = lab >= 0
    Mk = M[np.clip(lab, 0, None)]
    mx = xx * Mk[..., 0, 0] + yy * Mk[..., 1, 0] + Mk[..., 2, 0]
    my = xx * Mk[..., 0, 1] + yy * Mk[..., 1, 1] + Mk[..., 2, 1]
    mx = np.where(ok, mx, xx).astype(np.float32)
    my = np.where(ok, my, yy).astype(np.float32)
    return cv2.remap(im, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def read_app_frames(path, f0=None, f1=None):
    """Video -> gray frames re-timed to 25 fps (what the app records)."""
    import lipread_app as APP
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
