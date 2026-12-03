"""When should the app turn a face back to the front? (Recognizer(frontalize=True))

  python tools/bench/front_gate.py              # measure: data/bench/front_angles.json
  python tools/bench/front_gate.py report       # words wrong per gate

For every clip and angle of data/bench/angles_front.json, the turned clip is made again
exactly as angle_sweep.py made it and the angle the Recognizer measures on it (rotation
from the face to the straight-on average, as in Recognizer._to_front) is stored. The
report then reads each clip as the app would with a gate of G degrees: the turned-back
result (angles_front.json) when the measured turn is >= G, else the plain one
(angles.json).
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)
os.chdir(ROOT)
OUT = "data/bench/front_angles.json"


def turn_deg(R):
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))


def measure():
    import turn_face as T
    F = json.load(open("data/bench/angles_front.json"))
    res = json.load(open(OUT)) if os.path.exists(OUT) else {}
    clips = sorted({c for R in F.values() for c in R})
    for c in clips:
        if c in res:
            continue
        t = T.Turner(T.read_app_frames(f"data/ds/webcam/{c}.mkv"))
        res[c] = {}
        for key in F:
            if c not in F[key]:
                continue
            y, p = (int(v) for v in key.rstrip("F").split(","))
            try:
                res[c][key.rstrip("F")] = turn_deg(T.Turner(t.render(y, p)).to_front())
            except ValueError:
                res[c][key.rstrip("F")] = None
        json.dump(res, open(OUT, "w"))
        print(c, {k: round(v, 1) for k, v in res[c].items() if v is not None}, flush=True)


def report():
    from lib import norm, edit_distance
    M = json.load(open("data/bench/angles.json"))
    F = json.load(open("data/bench/angles_front.json"))
    A = json.load(open(OUT))
    conds = [k.rstrip("F") for k in F]
    print("measured turn (deg), median per angle: " + ", ".join(
        f"{k} {np.median([A[c][k] for c in A if A[c].get(k) is not None]):.0f}" for k in conds))
    for g in [None, 10, 15, 20, 25, 30, 35, 999]:
        row = []
        te = tn = 0
        for k in conds:
            e = n = 0
            for c in F[k + "F"]:
                if c not in M[k] or A.get(c, {}).get(k) is None:
                    continue
                use = F[k + "F"] if (g is None or A[c][k] >= g) else M[k]
                ref = norm(use[c]["ref"])
                e += edit_distance(ref, norm(use[c]["hyp"]))
                n += len(ref)
            row.append(f"{k} {100 * e / max(n, 1):4.1f}")
            te += e
            tn += n
        name = "always" if g is None else ("never" if g == 999 else f">= {g} deg")
        print(f"turn back {name:>9}: all {100 * te / max(tn, 1):4.1f} | " + "  ".join(row))


if __name__ == "__main__":
    report() if sys.argv[1:] == ["report"] else measure()
