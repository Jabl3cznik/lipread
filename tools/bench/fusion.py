"""Multi-take fusion: the same sentence mouthed 2-3 times, read jointly.

Candidates = union of each take's n-best. Every candidate is scored on every
take (decoder + CTC), the language model is added once, best total wins.

  python tools/bench/fusion.py <cache_dir> <nbest.json> [--lm 0.3] [--ctc 0.1]
"""
import argparse
import itertools
import json
import os
import sys
from collections import defaultdict

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib import Models, norm, edit_distance  # noqa: E402


def fuse(m, encs, nbests, ctc=0.1, lm=0.3, lm_per_take=False, topn=40, return_scores=False):
    cands = list(dict.fromkeys(h["text"] for nb in nbests for h in nb[:topn]))
    toks = [m.tok(c) or [1] for c in cands]
    tot = [0.0] * len(cands)
    for enc in encs:
        s = m.score(enc, toks, parts=("decoder", "ctc"))
        tot = [t + (1 - ctc) * a + ctc * b for t, a, b in zip(tot, s["decoder"], s["ctc"])]
    lms = m.score(torch.zeros(1, 1, 768), toks, parts=("lm",))["lm"]
    k = len(encs) if lm_per_take else 1
    vis = list(tot)
    tot = [t + k * lm * l for t, l in zip(tot, lms)]
    b = max(range(len(cands)), key=tot.__getitem__)
    if return_scores:
        return cands[b], vis[b], lms[b]
    return cands[b]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cache")
    ap.add_argument("nbest")
    ap.add_argument("--lm", type=float, default=0.3)
    ap.add_argument("--ctc", type=float, default=0.1)
    ap.add_argument("--weights")
    ap.add_argument("--save", help="save the fused readings of all takes of each sentence (json)")
    args = ap.parse_args()
    torch.set_num_threads(4)
    m = Models(beam=1, weights=args.weights)
    d = json.load(open(args.nbest))
    groups = defaultdict(list)
    for cid, r in d.items():
        groups[" ".join(norm(r["ref"]))].append(cid)
    groups = {k: sorted(v) for k, v in groups.items() if len(v) >= 2}
    print(f"{len(groups)} sentences with 2+ takes")
    enc = {c: torch.load(os.path.join(args.cache, c + ".pt"))["enc"] for v in groups.values() for c in v}

    def e(ref, hyp):
        return edit_distance(norm(ref), norm(hyp))

    for name, pick in [("same person (p1+p2)", lambda v: [c for c in v if c[:2] in ("p1", "p2")]),
                       ("person B + person A (p3+p1)", lambda v: [c for c in v if c[:2] in ("p3", "p1")]),
                       ("all three takes", lambda v: v)]:
        single_e = fused_e = words = single_n = 0
        for ref, v in groups.items():
            takes = pick(v)
            if len(takes) < 2:
                continue
            n = len(norm(ref))
            # single-take baseline: average errors over the takes
            single_e += sum(e(ref, d[c]["nbest"][0]["text"]) for c in takes) / len(takes)
            hyp = fuse(m, [enc[c] for c in takes], [d[c]["nbest"] for c in takes], args.ctc, args.lm)
            fused_e += e(ref, hyp)
            words += n
            single_n += 1
        if words:
            print(f"{name}: {single_n} sentences, single take {100 * single_e / words:.1f}% -> fused {100 * fused_e / words:.1f}%")

    if args.save:
        out = {}
        for ref, v in groups.items():
            text, vis, lms = fuse(m, [enc[c] for c in v], [d[c]["nbest"] for c in v], args.ctc, args.lm,
                                  return_scores=True)
            out[ref] = {"takes": v, "ref": d[v[0]]["ref"], "text": text, "vis": vis, "lm": lms}
        json.dump(out, open(args.save, "w"), indent=1)


if __name__ == "__main__":
    main()
