"""How well does the app read people who face the camera from an angle?

  python tools/bench/angle_sweep.py <out.json> "<yaw,pitch> <yaw,pitch> ..." [--threads 2]

Uses person A (data/bench/A_test.ids: 23 sentences x 2 takes, and the 254 single
words cut from them, data/bench/ww_A_test.json) and person B (data/bench/B_test.ids,
23 sentences). Every clip is turned with turn_face.py (0,0 = the real recording),
written as the app writes its clips (gray, 25 fps) and read with the app's Recognizer:
  * dictation: one take (each clip) and F10 (both takes of a sentence, person A)
  * list mode: each word with --list of all 63 test words
It also counts clips the face tracker could not read and how often the app's live
check (FaceCheck) would have asked the person to turn to the camera.
Results go to out.json (per condition, per clip, with the texts) as they come.
"""
import json
import os
import sys
import tempfile
import time

import cv2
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

PAD = 4
FRONT = "--front" in sys.argv


def text_of(cid):
    return open(f"data/ds/webcam/{cid}.txt", encoding="utf-8").read().strip()


def ids(path):
    return [l.strip() for l in open(path) if l.strip()]


def write(frames, path):
    APP.write_clip(frames, path)
    return path


def main():
    out_path, conds = sys.argv[1], [tuple(int(v) for v in c.split(",")) for c in sys.argv[2].split()]
    threads = int(sys.argv[sys.argv.index("--threads") + 1]) if "--threads" in sys.argv else 2
    torch.set_num_threads(threads)
    from lipread.recognizer import Recognizer
    rec = Recognizer()
    segs = json.load(open("data/bench/ww_A_test.json"))
    words = sorted({s["word"] for s in segs})
    tmpdir = tempfile.mkdtemp()
    wl = os.path.join(tmpdir, "list.txt")
    open(wl, "w").write("\n".join(words) + "\n")
    prof = "data/profiles/replayA/clips.tsv"
    refs = [l.split("\t")[1] for l in open(prof, encoding="utf-8") if l.strip()] if os.path.exists(prof) else []
    recl = Recognizer(word_list=wl, reference_clips=refs)
    check = APP.FaceCheck()

    A = ids("data/bench/A_test.ids")
    by_text = {}
    for c in A:
        by_text.setdefault(" ".join(norm(text_of(c))), []).append(c)
    pairs = [v[:2] for v in by_text.values() if len(v) >= 2]
    jobs = [("A", p) for p in pairs] + [("B", [c]) for c in ids("data/bench/B_test.ids")]

    if "--limit" in sys.argv:
        jobs = jobs[:int(sys.argv[sys.argv.index("--limit") + 1])]
    res = json.load(open(out_path)) if os.path.exists(out_path) else {}

    def read(r, path, again=False):
        try:
            return (r.again(path) if again else r.transcribe(path))[0], False
        except Exception as e:  # face tracker / crop failure
            print("   read failed:", type(e).__name__, str(e)[:80], flush=True)
            return "", True

    for person, clips in jobs:
        turners = {}
        for c in clips:
            try:
                turners[c] = T.Turner(T.read_app_frames(f"data/ds/webcam/{c}.mkv"))
            except Exception as e:
                print("no mesh", c, e)
        for cond in conds:
            key = f"{cond[0]},{cond[1]}" + ("F" if FRONT else "")
            R = res.setdefault(key, {})
            if all(c in R for c in clips):
                continue
            t0 = time.time()
            rendered = {c: turners[c].render(*cond) for c in clips if c in turners}
            if FRONT:  # turn the face back to the front first (the mesh is found again on the turned clip)
                for c in list(rendered):
                    try:
                        rendered[c] = T.Turner(rendered[c]).frontalize()[0]
                    except Exception as e:
                        print("   frontalize failed:", e, flush=True)
            paths = {c: write(f, os.path.join(tmpdir, f"{c}.mp4")) for c, f in rendered.items()}
            for c in reversed(clips):  # the first take last, so F10 below can add the second
                if c not in paths:
                    R[c] = {"ref": text_of(c), "hyp": "", "fail": True}
                    continue
                hyp, fail = read(rec, paths[c])
                fr = rendered[c][::10]
                warn = [check(cv2.cvtColor(f, cv2.COLOR_GRAY2BGR))[1] for f in fr]
                R[c] = {"ref": text_of(c), "hyp": hyp, "fail": fail,
                        "turn_warning": sum("Turn" in w for w in warn) / len(warn),
                        "no_face": sum("No face" in w for w in warn) / len(warn)}
            if person == "A" and len(clips) == 2 and all(c in paths for c in clips):
                hyp, fail = read(rec, paths[clips[1]], again=True)
                R[clips[0]]["f10"] = hyp
                # single words of these clips
                for c in clips:
                    wres = []
                    for s in [s for s in segs if s["clip"] == c]:
                        f = rendered[c][max(0, s["start"] - PAD):s["end"] + PAD + 1]
                        if len(f) < 3:
                            continue
                        h, fl = read(recl, write(f, os.path.join(tmpdir, "w.mp4")))
                        wres.append((s["word"], h.lower(), fl))
                    R[c]["words"] = wres
            for p in paths.values():
                os.remove(p)
            json.dump(res, open(out_path, "w"))
            print(f"{key} {person} {clips} ({time.time() - t0:.0f}s): " +
                  " | ".join(R[c]["hyp"] for c in clips), flush=True)
    summary(res)


def summary(res):
    for key, R in res.items():
        e = n = ef = nf = fail = 0
        wr = wn = 0
        warn = []
        per = {}
        for c, r in R.items():
            ref = norm(r["ref"])
            d = edit_distance(ref, norm(r["hyp"]))
            p = c.split("_")[0].replace("p2", "p1")
            pe = per.setdefault(p, [0, 0])
            pe[0] += d
            pe[1] += len(ref)
            e += d
            n += len(ref)
            fail += r["fail"]
            warn.append(r.get("turn_warning", 0))
            if "f10" in r:
                ef += edit_distance(ref, norm(r["f10"]))
                nf += len(ref)
            for w, h, fl in r.get("words", []):
                wr += (h == w)
                wn += 1
        pp = "  ".join(f"{'A' if p == 'p1' else 'B'} {100 * a / max(b, 1):.1f}%" for p, (a, b) in sorted(per.items()))
        print(f"yaw,pitch {key:>7}: one take {100 * e / max(n, 1):5.1f}% words wrong ({pp}), "
              f"F10 (A) {100 * ef / max(nf, 1):5.1f}%, list words (A) {100 * wr / max(wn, 1):3.0f}% right, "
              f"tracker failed {fail}/{len(R)}, app asks to turn {100 * np.mean(warn):.0f}% of the time")


if __name__ == "__main__":
    if sys.argv[1] == "summary":
        res = {}
        for p in sys.argv[2:]:
            for k, v in json.load(open(p)).items():
                res.setdefault(k, {}).update(v)
        summary(res)
    else:
        main()
