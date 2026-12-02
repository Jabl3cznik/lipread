"""Single-word experiments on a vocab_scores.py matrix.

  python tools/bench/words.py <scores.npz> [--nbest nbest.json]

score(word) = (1-c)*decoder + c*ctc + a*lm + b*zipf - g*magnet(word)
magnet(word) = mean of (1-c)*decoder + c*ctc over the OTHER clips (leave-one-out;
in the app: the person's setup recordings). Weights are picked by 2-fold
cross-validation over clips, so reported numbers are on clips not used for tuning.
"""
import argparse
import itertools
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib import norm  # noqa: E402


def load(path):
    z = np.load(path)
    return {k: z[k] for k in z.files}


def predict(z, rows, c, a, b, g, topk=1):
    vis = (1 - c) * z["dec"] + c * z["ctc"]  # N,V
    s = vis + a * z["lm"][None] + b * z["zipf"][None]
    if g:
        tot = vis.sum(0, keepdims=True)
        loo = (tot - vis) / (vis.shape[0] - 1)  # leave-one-out magnet reference
        s = s - g * loo
    s = s[rows]
    if topk == 1:
        return s.argmax(1)
    return np.argsort(-s, 1)[:, :topk]


def accuracy(z, rows, w, topk=1):
    truth = np.array([np.where(z["words"] == r.lower())[0][0] if (z["words"] == r.lower()).any() else -1
                      for r in z["refs"][rows]])
    p = predict(z, rows, *w, topk=topk)
    if topk == 1:
        return float((p == truth).mean())
    return float((p == truth[:, None]).any(1).mean())


GRID = list(itertools.product([0.0, 0.1, 0.3, 0.5, 1.0],      # c: ctc weight
                              [0.0, 0.1, 0.3, 0.5, 1.0],      # a: lm weight
                              [0.0, 0.5, 1.0, 2.0, 3.0],      # b: word-frequency weight
                              [0.0, 0.5, 1.0]))               # g: magnet correction


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scores")
    ap.add_argument("--nbest")
    args = ap.parse_args()
    z = load(args.scores)
    N = len(z["ids"])
    print(f"{N} clips, vocabulary {len(z['words'])}")
    if args.nbest:
        d = json.load(open(args.nbest))
        ok = sum(norm(d[c]["nbest"][0]["text"]) == norm(r) for c, r in zip(z["ids"], z["refs"]) if c in d)
        print(f"free recognition (current app): {ok}/{N} = {100 * ok / N:.0f}%")
    allr = np.arange(N)
    for name, w in [("vocab, visual only", (0.1, 0, 0, 0)), ("vocab + LM 0.3", (0.1, 0.3, 0, 0))]:
        print(f"{name}: {100 * accuracy(z, allr, w):.0f}%")
    folds = [allr[allr % 2 == 0], allr[allr % 2 == 1]]
    correct = 0
    for k in range(2):
        tune, test = folds[1 - k], folds[k]
        best = max(GRID, key=lambda w: accuracy(z, tune, w))
        acc = accuracy(z, test, best)
        correct += acc * len(test)
        print(f"fold {k}: best {best} tune {100 * accuracy(z, tune, best):.0f}% -> test {100 * acc:.0f}%")
    print(f"CROSS-VALIDATED single-word accuracy: {100 * correct / N:.0f}%")
    best = max(GRID, key=lambda w: accuracy(z, allr, w))
    print(f"best on all (optimistic) {best}: top1 {100 * accuracy(z, allr, best):.0f}%, "
          f"top3 {100 * accuracy(z, allr, best, 3):.0f}%, top5 {100 * accuracy(z, allr, best, 5):.0f}%")
    p = predict(z, allr, *best)
    wrong = [(r, z["words"][i]) for r, i in zip(z["refs"], p) if z["words"][i] != r.lower()]
    print("errors:", ", ".join(f"{a}->{b}" for a, b in wrong))


if __name__ == "__main__":
    main()
