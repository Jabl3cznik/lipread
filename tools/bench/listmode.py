"""Closed-list (list mode) experiments with test-time variants of the video.

  python tools/bench/listmode.py scores <cache_dir> <ids.txt> <out.npz>
  python tools/bench/listmode.py eval <out.npz>

Variants: base, mirror, shift left/right 3 px, speed 0.9x / 1.1x.
eval: accuracy with/without the magnet correction (leave-one-out over the other
clips) and with score averaging over variants; weights picked by 2-fold CV.
"""
import itertools
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib import Models, video_input, ctc_scores, active_span  # noqa: E402


def speed(v, f):
    T = v.shape[0]
    n = max(int(round(T / f)), 2)
    idx = torch.linspace(0, T - 1, n)
    lo = idx.floor().long()
    hi = idx.ceil().long().clamp(max=T - 1)
    w = (idx - lo).view(-1, 1, 1)
    return ((1 - w) * v[lo].float() + w * v[hi].float()).round().clamp(0, 255).to(torch.uint8)


def shift(v, dx):
    out = torch.roll(v, dx, dims=2)
    if dx > 0:
        out[:, :, :dx] = v[:, :, :1]
    else:
        out[:, :, dx:] = v[:, :, -1:]
    return out


VARIANTS = {
    "base": lambda v: v,
    "mirror": lambda v: torch.flip(v, dims=[2]),
    "left3": lambda v: shift(v, -3),
    "right3": lambda v: shift(v, 3),
    "slow0.9": lambda v: speed(v, 0.9),
    "fast1.1": lambda v: speed(v, 1.1),
    "trim": lambda v: v[slice(*active_span(v, pad=8, frac=0.35))],
}


def scores(cache, ids, out):
    torch.set_num_threads(4)
    m = Models(beam=1, load_lm=False)
    ids = [l.strip() for l in open(ids) if l.strip()]
    refs = [torch.load(os.path.join(cache, c + ".pt"))["text"] for c in ids]
    words = list(dict.fromkeys(r.lower() for r in refs))
    toks = [m.tok(w) for w in words]
    res = {}
    for name, fn in VARIANTS.items():
        dec = np.zeros((len(ids), len(words)), np.float32)
        ctc = np.zeros_like(dec)
        for n, cid in enumerate(ids):
            v = fn(torch.load(os.path.join(cache, cid + ".pt"))["video"])
            with torch.no_grad():
                enc = m.model.encode(video_input(v))
                dec[n] = m.score(enc, toks, parts=("decoder",))["decoder"]
                ctc[n] = ctc_scores(m.model.ctc.log_softmax(enc.unsqueeze(0))[0], toks).numpy()
        res[f"dec_{name}"], res[f"ctc_{name}"] = dec, ctc
        print(f"variant {name} done", flush=True)
    np.savez_compressed(out, ids=np.array(ids), refs=np.array(refs), words=np.array(words), **res)


def evaluate(path):
    z = np.load(path)
    words = list(z["words"])
    truth = np.array([words.index(r.lower()) for r in z["refs"]])
    N = len(truth)

    def acc(rows, variants, c, g, topk=1):
        s = sum((1 - c) * z[f"dec_{v}"] + c * z[f"ctc_{v}"] for v in variants) / len(variants)
        if g:
            s = s - g * (s.sum(0, keepdims=True) - s) / (N - 1)  # leave-one-out magnet reference
        s = s[rows]
        top = np.argsort(-s, 1)[:, :topk]
        return float((top == truth[rows, None]).any(1).mean())

    allr = np.arange(N)
    print(f"{N} clips, list of {len(words)} words")
    for vs in (["base"], ["trim"], ["base", "trim"], ["base", "mirror"], ["base", "left3", "right3"], ["base", "slow0.9", "fast1.1"],
               [v for v in VARIANTS if v != "trim"], list(VARIANTS)):
        line = " | ".join(f"magnet {g}: {100 * acc(allr, vs, 0.1, g):.0f}%" for g in (0.0, 0.5, 1.0))
        print(f"  {'+'.join(vs):45s} {line}")
    grid = list(itertools.product([("base",), tuple(VARIANTS)], [0.0, 0.1, 0.3, 0.5, 1.0], [0.0, 0.5, 1.0, 1.5]))
    folds = [allr[allr % 2 == 0], allr[allr % 2 == 1]]
    tot = 0
    for k in range(2):
        best = max(grid, key=lambda p: acc(folds[1 - k], *p))
        a = acc(folds[k], *best)
        tot += a * len(folds[k])
        print(f"  fold {k}: chosen {best[0] if len(best[0]) == 1 else 'all variants'}, ctc {best[1]}, "
              f"magnet {best[2]} -> test {100 * a:.0f}%")
    print(f"CROSS-VALIDATED list accuracy: {100 * tot / N:.0f}%")
    best = max(grid, key=lambda p: acc(allr, *p))
    print(f"top-3 with best setting: {100 * acc(allr, *best, topk=3):.0f}%, top-5: {100 * acc(allr, *best, topk=5):.0f}%")


if __name__ == "__main__":
    if sys.argv[1] == "scores":
        scores(*sys.argv[2:5])
    else:
        evaluate(sys.argv[2])
