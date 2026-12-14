"""Does calibrating the video to a person's sound library help?

  python tools/bench/calibrate.py <cache_dir> <library_pool.ids> <test.ids> <out.json> [--n 44] [--weights m.pth]

1. picks the library from the pool: the sentences covering every English sound (soundlib.pick_library)
2. searches zoom / shift / speed / contrast to maximise how well the lip reader fits the
   library's known text (no training)
3. decodes the test clips (beam 40 + language model) with and without the calibration
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib import Models, norm, edit_distance  # noqa: E402
from soundlib import pick_library, transform, IDENTITY  # noqa: E402

GRID = {"zoom": [0.8, 0.9, 1.0, 1.1, 1.2], "dy": [-8, -4, 0, 4, 8], "dx": [-6, -3, 0, 3, 6],
        "speed": [0.8, 0.9, 1.0, 1.1, 1.25], "contrast": [0, 1]}


def model_in(x):
    return ((x / 255.0) - 0.421).div(0.165).unsqueeze(0)


def fit(m, items, p):
    """mean per-token log-likelihood of the known text (0.9 decoder + 0.1 CTC)."""
    tot = 0.0
    for v, toks in items:
        with torch.no_grad():
            enc = m.model.encode(model_in(transform(v, p)))
        s = m.score(enc, [toks], parts=("decoder", "ctc"))
        tot += (0.9 * s["decoder"][0] + 0.1 * s["ctc"][0]) / (len(toks) + 1)
    return tot / len(items)


def search(m, items, log=print):
    best = dict(IDENTITY)
    cur = fit(m, items, best)
    log(f"  identity: fit {cur:.3f}")
    for rnd in range(2):
        changed = False
        for k, vals in GRID.items():
            for val in vals:
                if val == best[k]:
                    continue
                p = dict(best, **{k: val})
                f = fit(m, items, p)
                if f > cur + 1e-3:
                    best, cur, changed = p, f, True
            log(f"  round {rnd + 1} {k}: {best} fit {cur:.3f}")
        if not changed:
            break
    return best, cur


def wer(m, cache, ids, p):
    E = N = 0
    hyps = {}
    for cid in ids:
        d = torch.load(os.path.join(cache, cid + ".pt"))
        with torch.no_grad():
            enc = m.model.encode(model_in(transform(d["video"], p)))
        h = m.nbest(enc, 1)[0]["text"]
        ref = norm(d["text"])
        E += edit_distance(ref, norm(h))
        N += len(ref)
        hyps[cid] = h
    return E / N, hyps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cache")
    ap.add_argument("pool")
    ap.add_argument("test")
    ap.add_argument("out")
    ap.add_argument("--n", type=int, default=44)
    ap.add_argument("--weights")
    a = ap.parse_args()
    torch.set_num_threads(4)
    m = Models(weights=a.weights)
    pool = [l.strip() for l in open(a.pool) if l.strip()]
    texts = {c: torch.load(os.path.join(a.cache, c + ".pt"))["text"] for c in pool}
    lib, cover = pick_library([(c, texts[c]) for c in pool], a.n)
    print(f"library: {len(lib)} sentences; sounds covered >= 3 times: {sum(v >= 3 for v in cover.values())}/39, "
          f"missing: {[p for p, v in cover.items() if v == 0]}")
    items = [(torch.load(os.path.join(a.cache, c + ".pt"))["video"], m.tok(t)) for c, t in lib]
    best, f = search(m, items)
    test = [l.strip() for l in open(a.test) if l.strip()]
    w0, h0 = wer(m, a.cache, test, IDENTITY)
    w1, h1 = wer(m, a.cache, test, best) if best != IDENTITY else (w0, h0)
    print(f"calibration {best}\ntest WER: {100 * w0:.1f}% -> {100 * w1:.1f}%  ({len(test)} clips)")
    json.dump({"library": [c for c, _ in lib], "calibration": best, "wer_before": w0, "wer_after": w1,
               "hyps_before": h0, "hyps_after": h1}, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
