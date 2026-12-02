"""GRID sentences -> tools/personalize.py cache (for tuning the model to one GRID speaker).

  python tools/bench/grid_to_personalize.py <speaker_dir> <out_cache> <first> <last> [--lip-px 64]
Clips are taken in sorted order, indices first..last-1 (keep them apart from the test sentences).
"""
import glob
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))
from lib import Models, video_input  # noqa: E402
from grid_prep import load_roi  # noqa: E402
import personalize as P  # noqa: E402


def main(speaker_dir, out, first, last, lip_px=64):
    torch.set_num_threads(4)
    os.makedirs(out, exist_ok=True)
    m = Models(beam=1, load_lm=False)
    vids = sorted(glob.glob(os.path.join(speaker_dir, "*_lip_roi.mp4")))[int(first):int(last)]
    ids = []
    for p in vids:
        base = os.path.basename(p).split("_")[0]
        words = [l.split()[2] for l in open(os.path.join(speaker_dir, "align", base + ".align"))]
        text = " ".join(w for w in words if w not in ("sil", "sp"))
        video = video_input(load_roi(p, int(lip_px)))
        torch.save({"text": text, "video": video, "feats": P.frozen_features(m.model, video),
                    "blocks": P.N_TRAINABLE_BLOCKS}, os.path.join(out, base + ".pt"))
        ids.append(base)
    open(os.path.join(out, "ids.txt"), "w").write("\n".join(ids) + "\n")
    print(f"{len(ids)} clips")


if __name__ == "__main__":
    main(*sys.argv[1:])
