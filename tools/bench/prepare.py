"""Cache mouth crops and encoder outputs for a set of test clips.

Every later experiment (decoding settings, phrasebooks, word lists, fusion of
several takes...) then runs on the cache in seconds instead of re-reading video.

Usage:
  python tools/bench/prepare.py <manifest.tsv> <cache_dir> [--weights my.pth] [--workers 4]

manifest.tsv: <id>\t<video path>\t<text>
Writes <cache_dir>/<id>.pt = {"video": uint8 (T,88,88), "enc": float32 (T,768), "text": str}
Videos are re-timed to 25 fps by timestamp (like the app does).
"""
import argparse
import os
import sys
import traceback
from multiprocessing import Pool

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, HERE)

_pipe = None
_args = None


def load_frames_25(path):
    import numpy as np
    import torchvision
    frames, _, info = torchvision.io.read_video(path, pts_unit="sec")
    frames = frames.numpy()
    fps = float(info.get("video_fps") or 25.0)
    if abs(fps - 25.0) < 0.01:
        return frames
    n = len(frames)
    dur = n / fps
    n_out = max(int(round(dur * 25.0)), 1)
    idx = np.clip(np.round(np.arange(n_out) * fps / 25.0).astype(int), 0, n - 1)
    return frames[idx]


def init(args):
    global _pipe, _args
    import torch
    torch.set_num_threads(1)
    os.chdir(HERE)
    from pipelines.pipeline import InferencePipeline
    _pipe = InferencePipeline("configs/LRS3_V_WER19.1.ini", detector="mediapipe", face_track=True,
                              device=torch.device("cpu"))
    if args.weights:
        from lipread import profile_weights
        profile_weights.load_into(_pipe.model.model, args.weights)
    _pipe.model.model.eval()
    _args = args


def mouth_crops(path):
    """(T, 88, 88) uint8 mouth crops at 25 fps."""
    import torch
    frames = load_frames_25(path)
    det = _pipe.landmarks_detector
    lm = det.detect(frames, det.full_range_detector)
    if all(l is None for l in lm):
        lm = det.detect(frames, det.short_range_detector)
    vp = _pipe.dataloader.video_process
    crops = vp(frames, lm)
    if crops is None:
        raise RuntimeError("no face found")
    v = torch.tensor(crops)  # T,96,96 gray uint8
    off = (v.shape[1] - 88) // 2
    return v[:, off:off + 88, off:off + 88].contiguous()


def video_to_input(v):
    """uint8 (T,88,88) -> normalized model input (1,T,88,88)."""
    return ((v.float() / 255.0) - 0.421).div(0.165).unsqueeze(0)


def work(item):
    import torch
    cid, path, text = item
    out = os.path.join(_args.cache, cid + ".pt")
    if os.path.exists(out):
        return cid, "cached"
    try:
        v = mouth_crops(path)
        with torch.no_grad():
            enc = _pipe.model.model.encode(video_to_input(v))
        torch.save({"video": v, "enc": enc.squeeze(0).float() if enc.dim() == 3 else enc.float(), "text": text}, out)
        return cid, f"ok T={v.shape[0]}"
    except Exception as e:
        traceback.print_exc()
        return cid, f"FAILED {e}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("manifest")
    ap.add_argument("cache")
    ap.add_argument("--weights")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    args.cache = os.path.abspath(args.cache)
    os.makedirs(args.cache, exist_ok=True)
    items = []
    for line in open(args.manifest, encoding="utf-8"):
        if line.strip():
            cid, path, text = line.rstrip("\n").split("\t")
            items.append((cid, os.path.abspath(path), text))
    with Pool(args.workers, initializer=init, initargs=(args,)) as pool:
        for i, (cid, status) in enumerate(pool.imap_unordered(work, items), 1):
            print(f"[{i}/{len(items)}] {cid}: {status}", flush=True)


if __name__ == "__main__":
    main()
