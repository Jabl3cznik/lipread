"""Analyse n-best files of sentence clips.

  python tools/bench/sentences.py report  <nbest.json>
  python tools/bench/sentences.py rescore <nbest.json>      # cross-validated weight search
"""
import itertools
import json
import os
import sys
import zlib
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib import norm, edit_distance  # noqa: E402


def err_types(ref, hyp):
    """(sub, del, ins) by edit-distance backtrace."""
    r, h = norm(ref), norm(hyp)
    D = [[0] * (len(h) + 1) for _ in range(len(r) + 1)]
    for i in range(len(r) + 1):
        D[i][0] = i
    for j in range(len(h) + 1):
        D[0][j] = j
    for i in range(1, len(r) + 1):
        for j in range(1, len(h) + 1):
            D[i][j] = min(D[i - 1][j] + 1, D[i][j - 1] + 1, D[i - 1][j - 1] + (r[i - 1] != h[j - 1]))
    i, j, s, d, n = len(r), len(h), 0, 0, 0
    while i or j:
        if i and j and D[i][j] == D[i - 1][j - 1] + (r[i - 1] != h[j - 1]):
            s += r[i - 1] != h[j - 1]
            i, j = i - 1, j - 1
        elif i and D[i][j] == D[i - 1][j] + 1:
            d, i = d + 1, i - 1
        else:
            n, j = n + 1, j - 1
    return s, d, n


def wer_of(items, pick):
    e = w = 0
    for cid, r in items:
        hyp = pick(cid, r)
        e += edit_distance(norm(r["ref"]), norm(hyp))
        w += len(norm(r["ref"]))
    return 100.0 * e / max(w, 1)


def fold_of(ref, k=2):
    return zlib.crc32(" ".join(norm(ref)).encode()) % k


FEATS = ("decoder", "ctc", "lm", "ilm", "len", "lm2")


def total(h, w):
    return sum(w.get(f, 0.0) * h.get(f, 0.0) for f in FEATS)


def best_by(w):
    return lambda cid, r: max(r["nbest"], key=lambda h: total(h, w))["text"]


def report(path):
    d = json.load(open(path))
    items = sorted(d.items())
    print(f"{len(items)} clips")
    groups = defaultdict(list)
    for cid, r in items:
        groups[cid.split("_")[0]].append((cid, r))
    for g, its in sorted(groups.items()):
        print(f"  {g}: WER {wer_of(its, lambda c, r: r['nbest'][0]['text']):.1f}%  ({len(its)} clips)")
    print(f"ALL top-1 WER {wer_of(items, lambda c, r: r['nbest'][0]['text']):.1f}%")
    for n in (5, 10, 40):
        def oracle(c, r, n=n):
            return min(r["nbest"][:n], key=lambda h: edit_distance(norm(r["ref"]), norm(h["text"])))["text"]
        print(f"  oracle top-{n}: {wer_of(items, oracle):.1f}%")
    S = D = I = 0
    for cid, r in items:
        s, dd, i = err_types(r["ref"], r["nbest"][0]["text"])
        S, D, I = S + s, D + dd, I + i
    print(f"  errors: {S} substitutions, {D} deletions, {I} insertions")
    sent_ok = sum(norm(r["ref"]) == norm(r["nbest"][0]["text"]) for _, r in items)
    print(f"  sentences fully right: {sent_ok}/{len(items)}")
    conf = Counter()
    for cid, r in items:
        rr, hh = norm(r["ref"]), norm(r["nbest"][0]["text"])
        if len(rr) == len(hh):
            for a, b in zip(rr, hh):
                if a != b:
                    conf[(a, b)] += 1
    print("  common substitutions:", ", ".join(f"{a}->{b} x{c}" for (a, b), c in conf.most_common(15)))


def rescore(path):
    d = json.load(open(path))
    items = sorted(d.items())
    has = {f for f in FEATS if all(f in h for _, r in items for h in r["nbest"])}
    print("features:", sorted(has))
    grid = {
        "ctc": [0.1, 0.2, 0.3],
        "lm": [0.1, 0.2, 0.3, 0.4, 0.5],
        "ilm": [0.0, -0.1, -0.2, -0.3] if "ilm" in has else [0.0],
        "len": [0.0, 0.5, 1.0, 2.0],
        "lm2": [0.0, 0.2, 0.4] if "lm2" in has else [0.0],
    }
    combos = []
    for c, l, i, b, l2 in itertools.product(*grid.values()):
        combos.append({"decoder": 1 - c, "ctc": c, "lm": l, "ilm": i, "len": b, "lm2": l2})
    base = {"decoder": 0.9, "ctc": 0.1, "lm": 0.3}
    print(f"baseline weights: {wer_of(items, best_by(base)):.1f}%")
    tot_e = tot_w = 0
    for k in range(2):
        tune = [x for x in items if fold_of(x[1]["ref"]) != k]
        test = [x for x in items if fold_of(x[1]["ref"]) == k]
        best = min(combos, key=lambda w: wer_of(tune, best_by(w)))
        t_wer = wer_of(test, best_by(best))
        b_wer = wer_of(test, best_by(base))
        n = sum(len(norm(r["ref"])) for _, r in test)
        tot_e += t_wer * n
        tot_w += n
        print(f"fold {k}: tuned on {len(tune)} -> {best}  test {b_wer:.1f}% -> {t_wer:.1f}%")
    print(f"cross-validated WER: {tot_e / tot_w:.1f}%")
    best_all = min(combos, key=lambda w: wer_of(items, best_by(w)))
    print(f"best on all (optimistic): {best_all} -> {wer_of(items, best_by(best_all)):.1f}%")


if __name__ == "__main__":
    {"report": report, "rescore": rescore}[sys.argv[1]](sys.argv[2])
