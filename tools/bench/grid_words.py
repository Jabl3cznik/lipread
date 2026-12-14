"""Single-word tests on GRID: every word is cut out of its sentence and scored
against the 51-word GRID vocabulary.

  python tools/bench/grid_words.py scores <speaker_dir> <out.npz> [--limit 400] [--lip-px 64]
  python tools/bench/grid_words.py eval <out.npz>

eval reports, for the full 51-word list and the 25 letters alone:
  one take, + magnet correction, and fusion of 2 / 3 takes of the same word
  (scores of k different recordings of that word added up), with 95% intervals.
"""
import argparse
import glob
import os
import random
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib import Models, video_input, ctc_scores  # noqa: E402
from grid_prep import load_roi, list_clips  # noqa: E402

VOC = ("bin lay place set blue green red white at by in with a b c d e f g h i j k l m n o p q r s t u v x y z "
       "zero one two three four five six seven eight nine again now please soon").split()
LETTERS = [w for w in VOC if len(w) == 1]
PAD = 4


def scores(speaker_dir, out, limit, lip_px, weights=None, order=None):
    torch.set_num_threads(4)
    m = Models(beam=1, load_lm=False, weights=weights)
    toks = [m.tok(w) for w in VOC]
    vids = list_clips(speaker_dir, order)[:limit]
    S, W, CL = [], [], []
    for n, p in enumerate(vids):
        base = os.path.basename(p).split("_")[0]
        v = load_roi(p, lip_px)
        for line in open(os.path.join(speaker_dir, "align", base + ".align")):
            a, b, w = line.split()
            if w in ("sil", "sp"):
                continue
            seg = v[max(int(a) // 1000 - PAD, 0):int(b) // 1000 + PAD]
            with torch.no_grad():
                enc = m.model.encode(video_input(seg))
                dec = np.array(m.score(enc, toks, parts=("decoder",))["decoder"])
                ctc = ctc_scores(m.model.ctc.log_softmax(enc[None])[0], toks).numpy()
            S.append(np.stack([dec, ctc]))
            W.append(VOC.index(w))
            CL.append(n)
        if n % 25 == 0:
            print(f"[{n + 1}/{len(vids)}]", flush=True)
    np.savez_compressed(out, s=np.array(S, np.float32), w=np.array(W), clip=np.array(CL))


def ci(p, n):
    h = 1.96 * np.sqrt(max(p * (1 - p), 1e-9) / n)
    return f"{100 * p:.0f}% (+-{100 * h:.0f})"


def evaluate(path, c=0.1):
    z = np.load(path)
    s = (1 - c) * z["s"][:, 0] + c * z["s"][:, 1]  # N,51
    w = z["w"]
    N = len(w)
    print(f"{N} word recordings, {len(set(z['clip']))} sentences")
    for name, vocab in (("51 GRID words", list(range(len(VOC)))),
                        ("25 letters only", [VOC.index(x) for x in LETTERS])):
        rows = np.where(np.isin(w, vocab))[0]
        sv = s[rows][:, vocab]
        tv = np.array([vocab.index(x) for x in w[rows]])
        n = len(rows)
        # magnet reference: mean score of each item over recordings of OTHER words
        def magnet_ref(i_rows):
            return np.array([sv[tv != tv[i]].mean(0) for i in i_rows])
        ref = np.zeros_like(sv)
        for k in range(len(vocab)):
            ref[tv == k] = sv[tv != k].mean(0)
        print(f"\n{name}: {n} recordings, chance {100 / len(vocab):.0f}%")
        for g in (0.0, 0.5, 1.0):
            acc = (np.argmax(sv - g * ref, 1) == tv).mean()
            print(f"  one take, magnet {g}: {ci(acc, n)}")
        rng = random.Random(0)
        by = {k: list(np.where(tv == k)[0]) for k in range(len(vocab))}
        for takes in (2, 3):
            for g in (0.0, 1.0):
                ok = tot = 0
                for k, idx in by.items():
                    if len(idx) < takes:
                        continue
                    for i in idx:  # each recording, fused with (takes-1) other recordings of the same word
                        others = rng.sample([j for j in idx if j != i], takes - 1)
                        sc = sum(sv[j] - g * ref[j] for j in [i] + others)
                        ok += int(np.argmax(sc) == k)
                        tot += 1
                print(f"  {takes} takes fused, magnet {g}: {ci(ok / tot, tot)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("a")
    ap.add_argument("b", nargs="?")
    ap.add_argument("--limit", type=int, default=400)
    ap.add_argument("--lip-px", type=int, default=64)
    ap.add_argument("--weights")
    ap.add_argument("--order")
    x = ap.parse_args()
    if x.cmd == "scores":
        scores(x.a, x.b, x.limit, x.lip_px, x.weights, x.order)
    else:
        evaluate(x.a)
