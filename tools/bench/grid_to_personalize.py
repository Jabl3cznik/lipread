"""GRID sentences -> tools/personalize.py cache (for tuning the model to one GRID speaker).

  python tools/bench/grid_to_personalize.py <speaker_dir> <out_cache> <first> <last> [lip_px] [--words]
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


def main(speaker_dir, out, first, last, lip_px=64, words=False):
    torch.set_num_threads(4)
    os.makedirs(out, exist_ok=True)
    m = Models(beam=1, load_lm=False)
    vids = sorted(glob.glob(os.path.join(speaker_dir, "*_lip_roi.mp4")))[int(first):int(last)]
    ids = []
    for p in vids:
        base = os.path.basename(p).split("_")[0]
        al = [l.split() for l in open(os.path.join(speaker_dir, "align", base + ".align"))]
        al = [(int(a) // 1000, int(b) // 1000, w) for a, b, w in al if w not in ("sil", "sp")]
        roi = load_roi(p, int(lip_px))
        if words:  # one training clip per word (same cut as tools/bench/grid_words.py)
            items = [(f"{base}_{i}", w, roi[max(a - 4, 0):b + 4]) for i, (a, b, w) in enumerate(al)]
        else:
            items = [(base, " ".join(w for _, _, w in al), roi)]
        for cid, text, v in items:
            video = video_input(v)
            torch.save({"text": text, "video": video, "feats": P.frozen_features(m.model, video),
                        "blocks": P.N_TRAINABLE_BLOCKS}, os.path.join(out, cid + ".pt"))
            ids.append(cid)
    open(os.path.join(out, "ids.txt"), "w").write("\n".join(ids) + "\n")
    print(f"{len(ids)} clips")


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if a != "--words"]
    main(*args, words="--words" in sys.argv)
