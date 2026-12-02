"""Re-encode cached mouth crops with other model weights (no face detection again).

  python tools/bench/reencode.py <src_cache> <ids.txt> <dst_cache> --weights tuned.pth
"""
import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib import Models, video_input  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("ids")
    ap.add_argument("dst")
    ap.add_argument("--weights", required=True)
    a = ap.parse_args()
    torch.set_num_threads(4)
    os.makedirs(a.dst, exist_ok=True)
    m = Models(beam=1, load_lm=False, weights=a.weights)
    for cid in [l.strip() for l in open(a.ids) if l.strip()]:
        d = torch.load(os.path.join(a.src, cid + ".pt"))
        with torch.no_grad():
            d["enc"] = m.model.encode(video_input(d["video"]))
        torch.save(d, os.path.join(a.dst, cid + ".pt"))
    print("done")


if __name__ == "__main__":
    main()
