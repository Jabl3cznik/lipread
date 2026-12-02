"""GRID sentences read with the GRID sentence pattern (template decoding).

  python tools/bench/grid_templates.py <grid_cache_dir> [--limit 100] [--weights tuned.pth]
"""
import argparse
import glob
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib import Models, norm, edit_distance  # noqa: E402

SLOTS = [["bin", "lay", "place", "set"], ["blue", "green", "red", "white"], ["at", "by", "in", "with"],
         list("abcdefghijklmnopqrstuvxyz"), "zero one two three four five six seven eight nine".split(),
         ["again", "now", "please", "soon"]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cache")
    ap.add_argument("--limit", type=int, default=100)
    ap.add_argument("--weights")
    args = ap.parse_args()
    torch.set_num_threads(4)
    m = Models(beam=1, load_lm=False, weights=args.weights)
    E = W = S = 0
    slot_err = [0] * 6
    files = sorted(glob.glob(os.path.join(args.cache, "*.pt")))[:args.limit]
    for p in files:
        d = torch.load(p)
        h = m.template_decode(d["enc"], SLOTS)
        r, hh = norm(d["text"]), norm(h)
        E += edit_distance(r, hh)
        W += len(r)
        S += r == hh
        for i in range(min(6, len(r), len(hh))):
            slot_err[i] += r[i] != hh[i]
    print(f"{len(files)} sentences: template WER {100 * E / W:.1f}%, sentences fully right {S}/{len(files)}")
    print("errors per slot (command colour preposition letter digit adverb):", slot_err)


if __name__ == "__main__":
    main()
