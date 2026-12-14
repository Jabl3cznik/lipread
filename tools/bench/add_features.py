"""Add extra scores to every hypothesis of an n-best file.

  ilm  - the decoder's internal language model: decoder score with an all-zero video context
  lm2  - (optional) score from a second language model checkpoint (--lm2 model.pth)

Usage: python tools/bench/add_features.py <nbest.json> [--lm2 path.pth]
"""
import argparse
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib import Models  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("nbest")
    ap.add_argument("--lm2")
    args = ap.parse_args()
    torch.set_num_threads(4)
    m = Models(beam=1)
    d = json.load(open(args.nbest))
    zero = torch.zeros(1, 1, 768)
    lm2 = None
    if args.lm2:
        import copy
        lm2 = copy.deepcopy(m.lm)
        lm2.load_state_dict(torch.load(args.lm2, map_location="cpu"))
    for n, (cid, r) in enumerate(d.items()):
        toks = [m.tok(h["text"]) or [1] for h in r["nbest"]]
        ilm = m.score(zero, toks, parts=("decoder",))["decoder"]
        for h, s in zip(r["nbest"], ilm):
            h["ilm"] = s
        if lm2 is not None:
            keep = m.lm
            m.lm = lm2
            s2 = m.score(zero, toks, parts=("lm",))["lm"]
            m.lm = keep
            for h, s in zip(r["nbest"], s2):
                h["lm2"] = s
    json.dump(d, open(args.nbest, "w"))
    print(f"added features to {len(d)} clips")


if __name__ == "__main__":
    main()
