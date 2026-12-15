"""Does the start/end of a recording matter? (for a pre-roll buffer before F9)

  python tools/bench/edges.py [--ids A_test.ids B_test.ids]

The mouth crops are made once per clip (25 fps), then read (untuned, free dictation,
one take) as they are and with:
  cut0.2 / cut0.4  - the first 0.2 / 0.4 s removed (the person started before the key press)
  pad0.5           - 0.5 s of the first / last frame added at both ends (a still lead-in,
                     what a pre-roll buffer adds when the person waits)
Prints words wrong per person and variant; readings saved to data/bench/edges.json.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)
os.chdir(ROOT)
import torch  # noqa: E402
from lib import norm, edit_distance  # noqa: E402

FPS = 25


def variant(video, name):
    """video: (channels, frames, h, w)."""
    if name == "orig":
        return video
    if name.startswith("cut"):
        return video[:, round(float(name[3:]) * FPS):]
    if name.startswith("pad"):
        k = round(float(name[3:]) * FPS)
        first = video[:, :1].repeat(1, k, 1, 1)
        last = video[:, -1:].repeat(1, k, 1, 1)
        return torch.cat([first, video, last], dim=1)
    raise ValueError(name)


VARIANTS = ["orig", "cut0.2", "cut0.4", "pad0.5"]


def main():
    torch.set_num_threads(int(os.environ.get("BENCH_THREADS", 4)))
    from lipread.recognizer import Recognizer
    files = sys.argv[sys.argv.index("--ids") + 1:] if "--ids" in sys.argv else ["A_test.ids", "B_test.ids"]
    clips = [l.strip() for f in files for l in open(os.path.join("data/bench", f)) if l.strip()]
    out_path = "data/bench/edges.json"
    res = json.load(open(out_path)) if os.path.exists(out_path) else {}
    rec = Recognizer()
    for c in clips:
        if all(v in res.get(c, {}) for v in VARIANTS):
            continue
        path, tmp = rec._at_25fps(f"data/ds/webcam/{c}.mkv")
        video = rec.pipe.dataloader.load_data(path, rec.pipe.landmarks_detector(path))
        if tmp:
            os.remove(tmp)
        r = res.setdefault(c, {"ref": open(f"data/ds/webcam/{c}.txt", encoding="utf-8").read().strip()})
        for v in VARIANTS:
            if v not in r:
                enc = rec.encode_video(variant(video, v))
                r[v] = rec.decode_takes([(enc, None)], use_phrases=False)[0]
        json.dump(res, open(out_path, "w"))
        print(c, r, flush=True)
    report(res)


def report(res):
    for person, label in [("p1", "A"), ("p3", "B")]:
        row = []
        for v in VARIANTS:
            e = n = 0
            for c, r in res.items():
                if c.split("_")[0].replace("p2", "p1") != person or v not in r:
                    continue
                ref = norm(r["ref"])
                e += edit_distance(ref, norm(r[v]))
                n += len(ref)
            row.append(f"{v}: {100 * e / max(n, 1):.1f}%")
        print(label + "  " + "  ".join(row))


if __name__ == "__main__":
    main()
