"""Commands from your own examples (LipLearner-style): match a new clip against
recordings the person made of each command, instead of (or as well as) reading it.

  python tools/bench/own_examples.py

Person A's 254 recordings of 63 list words (cut from their test sentences; every word
recorded 2+ times). Each clip in turn is the query; the other recordings are the
person's examples. Compared, all with the setup-tuned profile angA_0_0 (full strength,
as list mode uses):
  list     the app's list mode (model score of each word + magnet correction)
  dtw-1    nearest example: distance between the encoder outputs (cosine, time-warped),
           one example per word
  dtw-all  same, every other recording of the word is an example
  fused    list score + a * example score (both scaled per query); a chosen on half the
           words' clips, tested on the other half and the other way round
"""
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import angle_library as AL  # noqa: E402  (chdirs to the repo)
from lipread import app as APP  # noqa: E402

CACHE = "data/cache/own_ex"
OUT = "data/bench/own_examples.json"  # (own_examples_any.json with --any-sentence)


def dtw(a, b):
    """Mean cosine distance along the best time alignment of a (Ta x D) and b (Tb x D)."""
    c = 1 - (a @ b.T)
    Ta, Tb = c.shape
    D = np.full((Ta + 1, Tb + 1), np.inf)
    L = np.zeros((Ta + 1, Tb + 1))
    D[0, 0] = 0
    for i in range(1, Ta + 1):
        for j in range(1, Tb + 1):
            prev = min((D[i - 1, j - 1], L[i - 1, j - 1]), (D[i - 1, j], L[i - 1, j]), (D[i, j - 1], L[i, j - 1]))
            D[i, j] = c[i - 1, j - 1] + prev[0]
            L[i, j] = prev[1] + 1
    return D[Ta, Tb] / L[Ta, Tb]


def main():
    torch.set_num_threads(int(os.environ.get("BENCH_THREADS", 4)))
    _, words = AL.test_clips("A", 0, 0)
    wl = os.path.join("data", "bench", "angle_clips", "A_words.txt")
    rec = APP.make_recognizer(AL.args_for("angA_0_0", wl))
    vocab = [w for w, _ in rec.word_list]
    os.makedirs(CACHE, exist_ok=True)
    encs, scores = [], []
    for k, (path, w) in enumerate(words):
        cp = os.path.join(CACHE, os.path.basename(path)[:-4] + ".pt")
        if os.path.exists(cp):
            d = torch.load(cp)
        else:
            enc = rec.encode_file(path)
            enc2 = enc if enc.dim() == 2 else enc[0]
            sc = rec._video([enc], [t for _, t in rec.word_list])
            if rec.word_ref:
                sc = [s - 1.0 * r for s, r in zip(sc, rec.word_ref)]  # MAGNET, one take
            d = {"enc": enc2.float(), "list": torch.tensor(sc)}
            torch.save(d, cp)
        e = torch.nn.functional.normalize(d["enc"], dim=-1).numpy()
        encs.append(e)
        scores.append(d["list"].numpy())
        if k % 25 == 0:
            print(f"  encoded {k + 1}/{len(words)}", flush=True)
    labels = [w for _, w in words]
    # which sentence each word was cut from: another take of the same sentence has the same
    # neighbouring words at the clip edges, which makes matching too easy
    sent = [" ".join(AL.norm(AL.text_of(os.path.basename(p).split("_w")[0]))) for p, _ in words]
    strict = "--any-sentence" not in sys.argv
    n = len(words)
    print("distances ...", flush=True)
    dist = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            dist[i, j] = dist[j, i] = dtw(encs[i], encs[j])
    idx = {w: [i for i in range(n) if labels[i] == w] for w in vocab}

    def example_score(i, k):
        """-(distance to the nearest of up to k other recordings) per vocabulary word."""
        out = np.full(len(vocab), -2.0)
        for v, w in enumerate(vocab):
            others = [j for j in idx.get(w, []) if j != i and (not strict or sent[j] != sent[i])][:k]
            if others:
                out[v] = -min(dist[i, j] for j in others)
        return out

    # a fair contest: only words recorded in 2+ different sentences, so every query has
    # examples of every candidate word; all methods choose among these words only
    if strict:
        keep_w = [v for v, w in enumerate(vocab) if len({sent[j] for j in idx.get(w, [])}) >= 2]
        keep_q = [i for i in range(n) if labels[i] in {vocab[v] for v in keep_w}]
        mask = np.full(len(vocab), -1e9)
        mask[keep_w] = 0
        print(f"fair contest: {len(keep_w)} words recorded in 2+ sentences, {len(keep_q)} clips")
    else:
        keep_q, mask = list(range(n)), np.zeros(len(vocab))
    scores = [s + mask for s in scores]

    def z(x):
        ok = x > -1e8
        m, sd = x[ok].mean(), x[ok].std() + 1e-9
        return np.where(ok, (x - m) / sd, -1e9)

    res = {}
    picks = {"list": [vocab[int(np.argmax(s))] for s in scores]}
    for k, name in ((1, "dtw-1"), (2, "dtw-2"), (3, "dtw-3"), (99, "dtw-all")):
        ex = [example_score(i, k) + mask for i in range(n)]
        picks[name] = [vocab[int(np.argmax(e))] for e in ex]
        alphas = [0, 0.25, 0.5, 1, 2, 4, 8]
        half = [sum(map(ord, labels[i])) % 2 for i in range(n)]  # split by word (fixed)
        grid = {a: [vocab[int(np.argmax(z(scores[i]) + a * z(ex[i])))] for i in range(n)] for a in alphas}
        acc = lambda p, sel: np.mean([p[i] == labels[i] for i in sel])
        fused = [None] * n
        for h in (0, 1):
            tune = [i for i in keep_q if half[i] == h]
            test = [i for i in keep_q if half[i] != h]
            a = max(alphas, key=lambda a: acc(grid[a], tune))
            for i in test:
                fused[i] = grid[a][i]
            print(f"  {name}: a = {a} chosen on half {h}")
        picks[f"list + {name}"] = fused
        res[f"grid {name}"] = {str(a): float(acc(grid[a], keep_q)) for a in alphas}
    picks["list"] = [vocab[int(np.argmax(s))] for s in scores]  # among the same words
    for name, p in picks.items():
        res[name] = float(np.mean([p[i] == labels[i] for i in keep_q]))
        print(f"{name:>16}: {100 * res[name]:.0f}% of {len(keep_q)} word clips right")
    n_ex = [len([j for j in idx[labels[i]] if j != i and (not strict or sent[j] != sent[i])]) for i in keep_q]
    print(f"examples per query: {np.mean(n_ex):.1f} on average, {sum(x == 0 for x in n_ex)} queries without any"
          + (" (examples only from other sentences)" if strict else ""))
    json.dump(res, open(OUT if strict else OUT.replace(".json", "_any.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
