"""Could the app keep learning from what the person dictates every day? (self-training)

  python tools/bench/daily_learn.py label            # read A's 69 'daily' clips with the setup-tuned model
  python tools/bench/daily_learn.py tune <arm>       # setup clips + daily clips -> personalize auto
  python tools/bench/daily_learn.py read <arm>       # A's test clips with that model (as angle_library.py)

Person A's webcam clips that are neither test clips nor setup (library) clips
(data/bench/dailyA.ids, 69 sentences, none of them a test sentence) stand for a few days of
use. The setup profile is angA_0_0 (tools/bench/angle_library.py setup A 0,0). Arms:
  conf   - the app's own readings of the daily clips, only those it was sure of
           (Recognizer.confidence >= UNSURE): what the app could collect unattended
  all    - all of the app's readings, sure or not
  true   - the true sentences (as if the person corrected every reading): upper bound
Results go to data/bench/daily_learn.json (key "<arm>|0,0|A"); the setup-only result
is "straight|0,0|A" in data/bench/angle_library.json.
"""
import json
import os
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)
os.chdir(ROOT)
from lipread import app as APP  # noqa: E402
from lipread import enrollment  # noqa: E402
import angle_library as AL  # noqa: E402
from replay import to_app_clip  # noqa: E402

SETUP = "angA_0_0"
LABELS = "data/bench/daily_labels.json"
OUT = "data/bench/daily_learn.json"


def daily_ids():
    return [l.strip() for l in open("data/bench/dailyA.ids") if l.strip()]


def clip_path(cid):
    d = os.path.join("data", "bench", "daily_clips")
    os.makedirs(d, exist_ok=True)
    p = os.path.join(d, cid + ".mp4")
    if not os.path.exists(p):
        to_app_clip(f"data/ds/webcam/{cid}.mkv", p)
    return p


def cmd_label():
    from lipread.recognizer import UNSURE
    rec = APP.make_recognizer(AL.args_for(SETUP))
    labels = json.load(open(LABELS)) if os.path.exists(LABELS) else {}
    for cid in daily_ids():
        if cid in labels:
            continue
        text, _ = rec.transcribe(clip_path(cid))
        labels[cid] = {"text": text, "conf": rec.confidence, "ref": AL.text_of(cid)}
        json.dump(labels, open(LABELS, "w"), indent=0)
        print(f"{cid} {rec.confidence:.2f} {text} | {labels[cid]['ref']}", flush=True)
    sure = [l for l in labels.values() if l["conf"] >= UNSURE]
    from lib import norm, edit_distance
    for name, ls in (("all", list(labels.values())), ("sure", sure)):
        e = sum(edit_distance(norm(l["ref"]), norm(l["text"])) for l in ls)
        n = sum(len(norm(l["ref"])) for l in ls)
        ex = sum(norm(l["ref"]) == norm(l["text"]) for l in ls)
        print(f"{name}: {len(ls)} readings, {100 * e / max(n, 1):.1f}% words wrong, {ex} exactly right")


def cmd_tune(arm):
    from lipread.recognizer import UNSURE
    labels = json.load(open(LABELS))
    name = f"dailyA_{arm}"
    prof = enrollment.profile_dir(name)
    if os.path.exists(os.path.join(prof, "model_full.pth")):
        print(name, "already tuned")
        return
    os.makedirs(prof, exist_ok=True)
    src = enrollment.profile_dir(SETUP)
    # the setup recordings (the reference clips and the first part of the tuning data)
    if not os.path.exists(os.path.join(prof, "clips")):
        shutil.copytree(os.path.join(src, "clips"), os.path.join(prof, "clips"))
    rows = [l.rstrip("\n").split("\t") for l in open(os.path.join(src, "manifest.tsv"), encoding="utf-8") if l.strip()]
    rows = [(f"{name}_{r[0].split('_', 2)[-1]}", r[1].replace(src, prof), r[2]) for r in rows]
    n_daily = 0
    for cid, l in labels.items():
        text = {"conf": l["text"] if l["conf"] >= UNSURE else None, "all": l["text"], "true": l["ref"]}[arm]
        if not text:
            continue
        rows.append((f"{name}_daily_{cid}", os.path.abspath(clip_path(cid)), text))
        n_daily += 1
    with open(os.path.join(prof, "manifest.tsv"), "w", encoding="utf-8") as f:
        for r in rows:
            f.write("\t".join(r) + "\n")
    shutil.copy(os.path.join(src, "clips.tsv"), os.path.join(prof, "clips.tsv"))
    with open(os.path.join(prof, "clips.tsv"), "w", encoding="utf-8") as f:  # clip paths in this profile
        for l in open(os.path.join(src, "clips.tsv"), encoding="utf-8"):
            f.write(l.replace(src, prof))
    open(os.path.join(prof, "done"), "w").close()
    t0 = time.time()
    out = subprocess.run([sys.executable, "tools/personalize.py", "auto", os.path.join(prof, "manifest.tsv"),
                          os.path.join(prof, "model.pth")], capture_output=True, text=True)
    keep = [l for l in (out.stdout + out.stderr).splitlines()
            if any(k in l for k in ("best val", "saved", "Error", "Traceback", "single words"))]
    print(f"{name}: {n_daily} daily clips + {len(rows) - n_daily} setup clips, tuned in {time.time() - t0:.0f} s\n    "
          + "\n    ".join(keep[-6:]), flush=True)
    if out.returncode:
        sys.exit("personalize failed")


def cmd_read(arm):
    AL.cmd_read(OUT, "A", 0, 0, arm, profile=f"dailyA_{arm}")


if __name__ == "__main__":
    {"label": lambda: cmd_label(), "tune": lambda: cmd_tune(sys.argv[2]),
     "read": lambda: cmd_read(sys.argv[2])}[sys.argv[1]]()
