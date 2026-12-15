"""Does reading a clip faster or slower help? (people mouth slowly for a lip reader)

  python tools/bench/tempo.py [--factors "0.8 0.9 1.1 1.25"] [--ids A_test.ids B_test.ids]

The mouth crops are made once per clip; for a factor f the frames are re-sampled to
play f times as fast (f > 1: fewer frames, quicker speech) and read with the app's
Recognizer (untuned, free dictation, one take). Prints words wrong per person and factor
and saves the readings to data/bench/tempo.json.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)
os.chdir(ROOT)
import torch  # noqa: E402
from lib import norm, edit_distance  # noqa: E402


def resample(video, f):
    """video: (channels, frames, h, w) as the reader's data loader gives it."""
    n = video.shape[1]
    idx = np.round(np.arange(0, n - 0.5, f)).astype(int)
    return video[:, np.clip(idx, 0, n - 1)]


def main():
    torch.set_num_threads(int(os.environ.get("BENCH_THREADS", 4)))
    from lipread.recognizer import Recognizer
    factors = [float(x) for x in sys.argv[sys.argv.index("--factors") + 1].split()] \
        if "--factors" in sys.argv else [0.8, 0.9, 1.0, 1.1, 1.25]
    files = sys.argv[sys.argv.index("--ids") + 1:] if "--ids" in sys.argv else ["A_test.ids", "B_test.ids"]
    clips = [l.strip() for f in files for l in open(os.path.join("data/bench", f)) if l.strip()]
    out_path = "data/bench/tempo.json"
    res = json.load(open(out_path)) if os.path.exists(out_path) else {}
    rec = Recognizer()
    for c in clips:
        if all(f"{f}" in res.get(c, {}) for f in factors):
            continue
        path, tmp = rec._at_25fps(f"data/ds/webcam/{c}.mkv")
        video = rec.pipe.dataloader.load_data(path, rec.pipe.landmarks_detector(path))
        if tmp:
            os.remove(tmp)
        r = res.setdefault(c, {"ref": open(f"data/ds/webcam/{c}.txt", encoding="utf-8").read().strip()})
        for f in factors:
            if f"{f}" in r:
                continue
            enc = rec.encode_video(resample(video, f))
            r[f"{f}"] = rec.decode_takes([(enc, None)], use_phrases=False)[0]
        json.dump(res, open(out_path, "w"))
        print(c, {k: v for k, v in r.items()}, flush=True)
    report(res, factors)


def report(res, factors):
    for person in ["p1", "p3"]:
        row = []
        for f in factors:
            e = n = 0
            for c, r in res.items():
                if c.split("_")[0].replace("p2", "p1") != person or f"{f}" not in r:
                    continue
                ref = norm(r["ref"])
                e += edit_distance(ref, norm(r[f"{f}"]))
                n += len(ref)
            row.append(f"x{f}: {100 * e / max(n, 1):.1f}%")
        print(("A" if person == "p1" else "B") + "  " + "  ".join(row))


if __name__ == "__main__":
    main()
