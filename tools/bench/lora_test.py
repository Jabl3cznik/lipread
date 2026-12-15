"""Low-rank tuning (LoRA) of the setup instead of full tuning: same accuracy or better?

  python tools/bench/lora_test.py tune <A|B> <rank> [--lr 5e-4] [--decoder]
  python tools/bench/lora_test.py read <A|B> <rank> [--lr 5e-4] [--decoder]

tune: profile ang<P>_0_0_lora<rank>... from the straight-on setup recordings of
      tools/bench/angle_library.py (same clips, same face crops: the cache is shared),
      tuned with `personalize.py auto --lora <rank>` (3 runs averaged, blend 0.7).
read: the person's test clips through the app's Recognizer with that profile
      (angle_library.py read, results in data/bench/lora_test.json), to set against
      "straight|0,0|<P>" in data/bench/angle_library.json (full tuning).
"""
import argparse
import os
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import angle_library as AL  # noqa: E402  (chdirs to the repo)
from lipread import enrollment  # noqa: E402

OUT = "data/bench/lora_test.json"


def name_of(a):
    return f"ang{a.person}_0_0_lora{a.rank}_lr{a.lr:g}" + ("_dec" if a.decoder else "")


def cmd_tune(a):
    name = name_of(a)
    src, prof = enrollment.profile_dir(AL.profile_name(a.person, 0, 0)), enrollment.profile_dir(name)
    if os.path.exists(os.path.join(prof, "model_full.pth")):
        print(name, "already tuned")
        return
    os.makedirs(prof, exist_ok=True)
    for f in ("manifest.tsv", "clips.tsv", "done"):
        shutil.copy(os.path.join(src, f), os.path.join(prof, f))
    if not os.path.exists(os.path.join(prof, "cache")):
        os.symlink(os.path.abspath(os.path.join(src, "cache")), os.path.join(prof, "cache"))
    cmd = [sys.executable, "tools/personalize.py", "auto", os.path.join(prof, "manifest.tsv"),
           os.path.join(prof, "model.pth"), "--lora", str(a.rank), "--lr", str(a.lr)]
    if not a.decoder:
        cmd.append("--encoder-only")
    t0 = time.time()
    out = subprocess.run(cmd, capture_output=True, text=True)
    keep = [l for l in (out.stdout + out.stderr).splitlines()
            if any(k in l for k in ("trainable", "best val", "saved", "Error", "Traceback", "single words"))]
    print(f"{name}: tuned in {time.time() - t0:.0f} s\n    " + "\n    ".join(keep[-8:]), flush=True)
    if out.returncode:
        sys.exit("personalize failed")
    for f in ("model.pth", "model_full.pth"):
        print(f"    {f}: {os.path.getsize(os.path.join(prof, f)) / 1e6:.0f} MB")


def cmd_read(a):
    AL.cmd_read(OUT, a.person, 0, 0, name_of(a), profile=name_of(a))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["tune", "read"])
    ap.add_argument("person")
    ap.add_argument("rank", type=int)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--decoder", action="store_true", help="also low-rank tune the decoder")
    a = ap.parse_args()
    {"tune": cmd_tune, "read": cmd_read}[a.cmd](a)
