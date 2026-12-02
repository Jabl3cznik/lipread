"""Turn GRID lip-ROI clips (bekalemu/grid-corpus-compressed, 128x128 lips only) into
benchmark cache entries. The model was trained on wider crops (nose to chin, lips
about half the width), so the lips are shrunk to `lip_px` and padded.

  python tools/bench/grid_prep.py <speaker_dir> <out_cache> [--lip-px 56] [--limit N]
Writes <id>.pt with video (T,88,88) uint8, enc, text, and "words": [(word, start_frame, end_frame)].
"""
import argparse
import glob
import os
import sys

import numpy as np
import torch
import torchvision

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib import Models, video_input  # noqa: E402


def list_clips(speaker_dir, order=None):
    """Clip paths, in the order of `order` (a file of clip names) if given, else sorted.
    GRID file names start with the command word, so sorted order is NOT a random sample:
    always pass a shuffled order when splitting into training and test clips."""
    vids = sorted(glob.glob(os.path.join(speaker_dir, "*_lip_roi.mp4")))
    if order:
        by = {os.path.basename(v).split("_")[0]: v for v in vids}
        vids = [by[n.strip()] for n in open(order) if n.strip() in by]
    return vids


def load_roi(path, lip_px):
    v = torchvision.io.read_video(path, pts_unit="sec")[0]  # T,H,W,3
    g = (0.299 * v[..., 0] + 0.587 * v[..., 1] + 0.114 * v[..., 2]).float()  # T,128,128
    s = torch.nn.functional.interpolate(g[:, None], size=(lip_px, lip_px), mode="area")[:, 0]
    out = torch.empty(g.shape[0], 88, 88)
    out[:] = s.mean((1, 2), keepdim=True)  # pad with the clip's mean brightness
    o = (88 - lip_px) // 2
    r = min(o + 6, 88 - lip_px)  # lips sit a little below the centre in the model's crops
    out[:, r:r + lip_px, o:o + lip_px] = s
    return out.round().clamp(0, 255).to(torch.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("speaker_dir")
    ap.add_argument("out")
    ap.add_argument("--lip-px", type=int, default=56)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--weights")
    ap.add_argument("--order", help="file of clip names in the order to use (see list_clips)")
    args = ap.parse_args()
    torch.set_num_threads(4)
    os.makedirs(args.out, exist_ok=True)
    m = Models(beam=1, load_lm=False, weights=args.weights)
    vids = list_clips(args.speaker_dir, args.order)
    if args.limit:
        vids = vids[:args.limit]
    spk = os.path.basename(os.path.dirname(os.path.dirname(vids[0])).rstrip("/")) if vids else "s"
    for n, p in enumerate(vids):
        base = os.path.basename(p).split("_")[0]
        cid = f"g{spk.lstrip('s')}_{base}"
        out = os.path.join(args.out, cid + ".pt")
        if os.path.exists(out):
            continue
        al = os.path.join(args.speaker_dir, "align", base + ".align")
        words = []
        for line in open(al):
            a, b, w = line.split()
            if w not in ("sil", "sp"):
                words.append((w, int(a) // 1000, int(b) // 1000))
        v = load_roi(p, args.lip_px)
        with torch.no_grad():
            enc = m.model.encode(video_input(v))
        torch.save({"video": v, "enc": enc, "text": " ".join(w for w, _, _ in words), "words": words}, out)
        if n % 50 == 0:
            print(f"[{n + 1}/{len(vids)}] {cid}", flush=True)


if __name__ == "__main__":
    main()
