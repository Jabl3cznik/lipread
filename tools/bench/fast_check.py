"""Is the faster search the same search? Texts, 40-best lists and times, clip by clip.

  python tools/bench/fast_check.py run <tag>          # LIPREAD_FAST=0 for the old search
  python tools/bench/fast_check.py compare <tag_a> <tag_b>
  python tools/bench/fast_check.py files              # clip file -> encoding, old way vs new

run: the 69 test clips (person A 23 sentences x 2 takes, person B 23), mouth crops made
once and cached (data/cache/speed_crops), read with the app's Recognizer (int8, untuned):
one take (each clip: typed text, the 40 best guesses with scores, confidence, seconds)
and F10 (both takes of each of A's sentences). Saved to data/bench/fast_<tag>.json.
compare: how many clips read the same, words wrong (A, B, F10) and seconds per reading.
files: the same clips written as the app writes them (gray, 25 fps, mp4v; cached in
data/cache/speed_clips), then turned into encodings by Recognizer.encode_file (turn check on,
as in the app) - with the face points given (as LiveFaces gives them) and without - and the
old way (each stage decoding the file itself). Checks the turn angle and the encoding are
identical and prints the seconds per clip of both.
"""
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)
os.chdir(ROOT)
import torch  # noqa: E402
from lib import norm, edit_distance  # noqa: E402

CROPS = "data/cache/speed_crops"


def ids(p):
    return [l.strip() for l in open(p) if l.strip()]


def text_of(c):
    return open(f"data/ds/webcam/{c}.txt", encoding="utf-8").read().strip()


def clips():
    A, B = ids("data/bench/A_test.ids"), ids("data/bench/B_test.ids")
    pairs = {}
    for c in A:
        pairs.setdefault(" ".join(norm(text_of(c))), []).append(c)
    return A, B, [v[:2] for v in pairs.values() if len(v) >= 2]


def run(tag):
    from lipread.recognizer import Recognizer
    torch.set_num_threads(int(os.environ.get("BENCH_THREADS", 4)))
    A, B, pairs = clips()
    rec = Recognizer()
    os.makedirs(CROPS, exist_ok=True)
    videos = {}
    for c in A + B:
        p = os.path.join(CROPS, c + ".pt")
        if not os.path.exists(p):
            path, tmp = rec._at_25fps(f"data/ds/webcam/{c}.mkv")
            torch.save(rec.pipe.dataloader.load_data(path, rec.pipe.landmarks_detector(path)), p)
            if tmp:
                os.remove(tmp)
        videos[c] = torch.load(p)
    # warm-up (first call allocates)
    rec.decode_takes([(rec.encode_video(videos[A[0]]), None)], use_phrases=False)
    out = {"one": {}, "f10": {}}
    steps = []
    for c in A + B:
        t0 = time.time()
        enc = rec.encode_video(videos[c])
        te = time.time()
        text = rec.decode_takes([(enc, None)], use_phrases=False)[0]
        t1 = time.time()
        nb = rec.takes[0][1]
        steps.append(getattr(rec.avsr.beam_search, "steps_run", None))
        out["one"][c] = {"text": text, "nbest": [[t, round(s, 4)] for t, s in nb], "conf": rec.confidence,
                         "seconds": t1 - t0, "encoder": te - t0}
    for a, b in pairs:
        rec.decode_takes([(rec.encode_video(videos[a]), None)], use_phrases=False)
        first = rec.takes
        t0 = time.time()
        enc = rec.encode_video(videos[b])
        text = rec.decode_takes(first + [(enc, None)], use_phrases=False)[0]
        out["f10"][a] = {"text": text, "seconds": time.time() - t0}
    out["stopped_early"] = getattr(rec.avsr.beam_search, "stopped_early", 0)
    json.dump(out, open(f"data/bench/fast_{tag}.json", "w"), indent=0)
    summary(tag, out)


def files():
    import numpy as np
    from lipread import recognizer as R
    torch.set_num_threads(int(os.environ.get("BENCH_THREADS", 4)))
    A, B, _ = clips()
    rec = R.Recognizer(frontalize=True)
    out_dir = "data/cache/speed_clips"
    os.makedirs(out_dir, exist_ok=True)

    def old_way(path, landmarks):  # encode_file as it was before read_frames
        p2, tmp2, yaw = R.to_front(path)
        if tmp2 or landmarks is None:
            landmarks = rec.pipe.landmarks_detector(p2)
        video = rec.pipe.dataloader.load_data(p2, landmarks)
        if tmp2:
            os.remove(tmp2)
        return rec.encode_video(video), yaw

    T = {"old, points given": [], "new, points given": [], "old, points found": [], "new, points found": []}
    same = same_yaw = 0
    for k, c in enumerate(A + B):
        path = os.path.join(out_dir, c + ".mp4")
        if not os.path.exists(path):
            tmp_path, tmp = rec._at_25fps(f"data/ds/webcam/{c}.mkv")
            os.replace(tmp_path, path) if tmp else __import__("shutil").copy(tmp_path, path)
        lm = rec.pipe.landmarks_detector(path)
        for found in (False, True):
            give = None if found else [None if x is None else x.copy() for x in lm]
            t = time.time()
            e_old, yaw_old = old_way(path, give)
            t1 = time.time()
            give = None if found else [None if x is None else x.copy() for x in lm]
            e_new = rec.encode_file(path, give)
            t2 = time.time()
            tag = "found" if found else "given"
            T[f"old, points {tag}"].append(t1 - t)
            T[f"new, points {tag}"].append(t2 - t1)
            same += bool(torch.equal(e_old, e_new))
            same_yaw += yaw_old == rec.last_yaw
        if k % 10 == 0:
            print(f"  {k + 1}/{len(A + B)}", flush=True)
    n = 2 * len(A + B)
    print(f"identical encodings: {same}/{n}, identical turn angle: {same_yaw}/{n}")
    for k, v in T.items():
        print(f"  {k}: {np.mean(v[1:]):.3f} s per clip (file to encoding)")


def wer(rows, keys):
    e = n = 0
    for k in keys:
        ref = norm(text_of(k))
        e += edit_distance(ref, norm(rows[k]["text"]))
        n += len(ref)
    return 100 * e / n


def summary(tag, R):
    A, B, pairs = clips()
    one = R["one"]
    t1 = sum(one[c]["seconds"] for c in one) / len(one)
    tf = sum(r["seconds"] for r in R["f10"].values()) / len(R["f10"])
    print(f"{tag:>8}: one take A {wer(one, A):.1f}% B {wer(one, B):.1f}%, F10 {wer(R['f10'], [a for a, _ in pairs]):.1f}%"
          f" | {t1:.2f} s per reading (encoder {sum(one[c]['encoder'] for c in one) / len(one):.2f} s), F10 {tf:.2f} s"
          f" | stopped early: {R.get('stopped_early', 0)} of {len(one)}")


def compare(a, b):
    Ra, Rb = (json.load(open(f"data/bench/fast_{t}.json")) for t in (a, b))
    summary(a, Ra)
    summary(b, Rb)
    same = sum(Ra["one"][c]["text"] == Rb["one"][c]["text"] for c in Ra["one"])
    same_nb = sum([t for t, _ in Ra["one"][c]["nbest"]] == [t for t, _ in Rb["one"][c]["nbest"]] for c in Ra["one"])
    dmax = max(abs(x[1] - y[1]) for c in Ra["one"] for x, y in zip(Ra["one"][c]["nbest"], Rb["one"][c]["nbest"]))
    dconf = max(abs((Ra["one"][c]["conf"] or 0) - (Rb["one"][c]["conf"] or 0)) for c in Ra["one"])
    same_f = sum(Ra["f10"][k]["text"] == Rb["f10"][k]["text"] for k in Ra["f10"])
    print(f"same typed text: {same}/{len(Ra['one'])} one take, {same_f}/{len(Ra['f10'])} F10; "
          f"same 40-best list: {same_nb}/{len(Ra['one'])} (largest score difference {dmax:.4f}, "
          f"confidence {dconf:.4f})")
    for c in Ra["one"]:
        if Ra["one"][c]["text"] != Rb["one"][c]["text"]:
            print(f"   {c}: {Ra['one'][c]['text']}  |  {Rb['one'][c]['text']}")


if __name__ == "__main__":
    {"files": files, "run": lambda: run(sys.argv[2]), "compare": lambda: compare(sys.argv[2], sys.argv[3])}[sys.argv[1]]()
