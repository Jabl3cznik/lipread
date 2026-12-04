"""Phrasebook (open-set) experiments for long statements.

  python tools/bench/phrasebook.py matrix <cache_dir> <nbest.json> <distractors.txt> <out.npz>
  python tools/bench/phrasebook.py eval   <out.npz> <nbest.json> [fused.json from fusion.py --save]

matrix: video score (0.9*decoder + 0.1*CTC) of every candidate phrase on every clip,
        plus the language-model score of every phrase.
eval:   simulates phrasebooks holding a share of the test sentences plus all the
        distractor phrases (5 random books per share) and compares decision rules.
"""
import json
import os
import random
import re
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib import Models, norm, edit_distance, ctc_scores  # noqa: E402

C = 0.1  # CTC weight in the video score


def key(s):
    return " ".join(norm(s))


def matrix(cache, nbest, distractors, out, weights=None):
    torch.set_num_threads(int(os.environ.get("BENCH_THREADS", 4)))
    d = json.load(open(nbest))
    ids = sorted(d)
    test = list(dict.fromkeys(d[c]["ref"] for c in ids))
    seen = {key(t) for t in test}
    dis = [l.strip() for l in open(distractors) if l.strip() and not l.startswith("#")]
    dis = list(dict.fromkeys(x for x in dis if key(x) not in seen))
    phrases = test + dis
    m = Models(beam=1, weights=weights)
    toks = [m.tok(p) for p in phrases]
    lm = np.array(m.score(torch.zeros(1, 1, 768), toks, parts=("lm",))["lm"], np.float32)
    vis = np.zeros((len(ids), len(phrases)), np.float32)
    part = out + ".part.npy"  # resume after an interruption (rows done so far)
    done = 0
    if os.path.exists(part):
        old = np.load(part)
        if old.shape[1] == len(phrases):
            done = len(old)
            vis[:done] = old
    for n, cid in enumerate(ids):
        if n < done:
            continue
        enc = torch.load(os.path.join(cache, cid + ".pt"))["enc"]
        s = m.score(enc, toks, parts=("decoder",))
        with torch.no_grad():
            ctc = ctc_scores(m.model.ctc.log_softmax(enc.unsqueeze(0))[0], toks)
        vis[n] = (1 - C) * np.array(s["decoder"]) + C * ctc.numpy()
        np.save(part, vis[:n + 1])
        print(f"[{n + 1}/{len(ids)}] {cid}", flush=True)
    np.savez_compressed(out, ids=np.array(ids), phrases=np.array(phrases), n_test=len(test), lm=lm, vis=vis)
    if os.path.exists(part):
        os.remove(part)


def evaluate(npz, nbest, verbose=True, fused=None):
    z = np.load(npz)
    d = json.load(open(nbest))
    ids, phrases, vis, lm = list(z["ids"]), list(z["phrases"]), z["vis"], z["lm"]
    n_test = int(z["n_test"])
    refs = [d[c]["ref"] for c in ids]
    truth = np.array([phrases.index(r) for r in refs])
    spk = np.array([c[:2].replace("p2", "p1") for c in ids])  # p1+p2 = person A, p3 = person B
    free = [d[c]["nbest"][0] for c in ids]
    free_vis = np.array([(1 - C) * h["decoder"] + C * h["ctc"] for h in free])
    free_lm = np.array([h["lm"] for h in free])
    words = np.array([len(norm(r)) for r in refs])
    free_err = np.array([edit_distance(norm(r), norm(h["text"])) for r, h in zip(refs, free)])
    # magnet reference: mean score of each phrase on the same speaker's clips of OTHER sentences
    ref = np.zeros_like(vis)
    for i in range(len(ids)):
        mask = (spk == spk[i]) & (np.arange(len(ids)) != i)
        other = vis[mask]
        same = truth[mask][:, None] == np.arange(len(phrases))[None]
        ref[i] = np.nanmean(np.where(same, np.nan, other), 0)
    ntakes = np.ones(len(ids))
    if fused:  # one unit per sentence: all its takes read together
        f = json.load(open(fused))
        pos = {c: i for i, c in enumerate(ids)}
        units = [[pos[c] for c in u["takes"] if c in pos] for u in f.values()]
        keep = [k for k, u in enumerate(units) if u]
        fl = [list(f.values())[k] for k in keep]
        units = [units[k] for k in keep]
        vis = np.stack([vis[u].sum(0) for u in units])
        ref = np.stack([ref[u].sum(0) for u in units])
        truth = np.array([truth[u[0]] for u in units])
        refs = [refs[u[0]] for u in units]
        words = np.array([len(norm(r)) for r in refs])
        free_vis = np.array([u["vis"] for u in fl])
        free_lm = np.array([u["lm"] for u in fl])
        free_err = np.array([edit_distance(norm(r), norm(u["text"])) for r, u in zip(refs, fl)])
        ntakes = np.array([len(u) for u in units], float)
        ids = [str(k) for k in range(len(units))]
        print(f"fused mode: {len(units)} sentences, {int(ntakes.sum())} takes")
    phrase_err = {}

    def perr(i, p):
        if (i, p) not in phrase_err:
            phrase_err[(i, p)] = edit_distance(norm(refs[i]), norm(phrases[p]))
        return phrase_err[(i, p)]

    def run(book, rule, p1, p2):
        """returns (errors, words, phrases typed, phrases typed right)"""
        b = np.array(sorted(book))
        e = typed = right = 0
        for i in range(len(ids)):
            s = vis[i, b] - (p2 * ref[i, b] if rule == "R1" else 0)
            j = b[int(np.argmax(s))]
            if rule == "R0":
                use = vis[i, j] >= free_vis[i] - p1 * ntakes[i]
            else:
                use = vis[i, j] + p1 * ntakes[i] >= free_vis[i] + 0.3 * free_lm[i]
            if use:
                typed += 1
                er = perr(i, j)
                right += er == 0
                e += er
            else:
                e += free_err[i]
        return e, words.sum(), typed, right

    rng = random.Random(0)
    test_ids = list(range(n_test))
    dis_ids = list(range(n_test, len(phrases)))
    books = {}
    for share in (0.0, 0.25, 0.5, 0.75, 1.0):
        books[share] = [set(rng.sample(test_ids, int(round(share * n_test)))) | set(dis_ids) for _ in range(5)]
    rules = {"R0": [(m, 0) for m in (4, 6, 8, 10, 12, 15)],
             "R1": [(b, g) for b in (-8, -4, -2, 0, 2, 4, 6, 8) for g in (0.0, 0.5, 1.0)]}
    # tune each rule on the books with seeds 0-1, report on seeds 2-4 (all shares pooled)
    out = {}
    for rule, grid in rules.items():
        def cost(params, seeds):
            return sum(run(books[s][k], rule, *params)[0] for s in books for k in seeds)
        best = min(grid, key=lambda p: cost(p, (0, 1)))
        out[rule] = best
        if verbose:
            print(f"\n{rule} chosen on books 0-1: {best}   (results on books 2-4)")
            print("  share in book | WER   | phrases typed | typed exactly right")
        for s in books:
            E = W = T = R = 0
            for k in (2, 3, 4):
                e, w, t, r = run(books[s][k], rule, *best)
                E, W, T, R = E + e, W + w, T + t, R + r
            if verbose:
                print(f"  {int(s * 100):3d}%          | {100 * E / W:5.1f}% | {T / 3:6.1f} of {len(ids)} | "
                      f"{100 * R / max(T, 1):.0f}%")
    # closed list (everything in the book): sentence accuracy with / without magnet
    allb = np.arange(n_test)
    for g in (0.0, 1.0):
        ok = sum(allb[np.argmax(vis[i, allb] - g * ref[i, allb])] == truth[i] for i in range(len(ids)))
        print(f"closed list of {n_test} sentences, magnet {g}: {ok}/{len(ids)} right")
    return out


if __name__ == "__main__":
    if sys.argv[1] == "matrix":
        matrix(*sys.argv[2:7])
    else:
        evaluate(sys.argv[2], sys.argv[3], fused=sys.argv[4] if len(sys.argv) > 4 else None)
