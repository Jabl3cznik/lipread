"""Beam-search every cached clip and save the n-best list with per-scorer scores.

Usage:
  python tools/bench/decode.py <cache_dir> <ids.txt|all> <out.json> [--beam 40] [--ctc 0.1] [--lm 0.3] [--workers 4]

out.json: {id: {"ref": text, "nbest": [{"text", "score", "decoder", "ctc", "lm", "len"}...]}}
"""
import argparse
import glob
import json
import os
import sys
from multiprocessing import Pool

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

_m = None


def init(args):
    global _m
    import torch
    torch.set_num_threads(1)
    os.chdir(HERE)
    from lib import Models
    _m = Models(beam=args.beam, ctc=args.ctc, lm=args.lm, weights=args.weights)
    _m.args = args


def work(path):
    import torch
    d = torch.load(path)
    cid = os.path.basename(path)[:-3]
    return cid, {"ref": d["text"], "nbest": _m.nbest(d["enc"])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cache")
    ap.add_argument("ids")
    ap.add_argument("out")
    ap.add_argument("--beam", type=int, default=40)
    ap.add_argument("--ctc", type=float, default=0.1)
    ap.add_argument("--lm", type=float, default=0.3)
    ap.add_argument("--weights")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    paths = sorted(glob.glob(os.path.join(args.cache, "*.pt")))
    if args.ids != "all":
        want = {l.strip() for l in open(args.ids) if l.strip()}
        paths = [p for p in paths if os.path.basename(p)[:-3] in want]
    res = json.load(open(args.out)) if os.path.exists(args.out) else {}
    paths = [p for p in paths if os.path.basename(p)[:-3] not in res]
    with Pool(args.workers, initializer=init, initargs=(args,)) as pool:
        for i, (cid, r) in enumerate(pool.imap_unordered(work, paths), 1):
            res[cid] = r
            print(f"[{i}/{len(paths)}] {cid}: {r['nbest'][0]['text']!r}  (ref {r['ref']!r})", flush=True)
            if i % 20 == 0:
                json.dump(res, open(args.out, "w"))
    json.dump(res, open(args.out, "w"))


if __name__ == "__main__":
    main()
