"""Convert benchmark cache entries to tools/personalize.py's cache format (no face detection again).

  python tools/bench/to_personalize.py <bench_cache_dir> <ids.txt> <personalize_cache_dir>
"""
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))
from lib import Models, video_input  # noqa: E402
import personalize as P  # noqa: E402


def main(src, ids, dst):
    torch.set_num_threads(4)
    os.makedirs(dst, exist_ok=True)
    m = Models(beam=1, load_lm=False)
    for cid in [l.strip() for l in open(ids) if l.strip()]:
        out = os.path.join(dst, cid + ".pt")
        if os.path.exists(out):
            continue
        d = torch.load(os.path.join(src, cid + ".pt"))
        video = video_input(d["video"])
        feats = P.frozen_features(m.model, video)
        torch.save({"text": d["text"], "video": video, "feats": feats, "blocks": P.N_TRAINABLE_BLOCKS}, out)
    print("done")


if __name__ == "__main__":
    main(*sys.argv[1:4])
