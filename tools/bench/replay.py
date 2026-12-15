"""Replay a user through the app's own code (no benchmark shortcuts).

  python tools/bench/replay.py <profile_name> <library.ids> <library_words.json> <test.ids> <test_words.json> [--tune]

Builds data/profiles/<name>/ from the person's webcam videos exactly as the setup would
(sentence clips + single-word clips, re-timed to 25 fps and written with the app's
write_clip), builds the sound library, runs `tools/personalize.py auto` (--tune), then
reads the test videos with the app's Recognizer (make_recognizer, transcribe, again):
  * free dictation: one take, and a second take with F10 (again)
  * list mode (--list of all test words): one take, and F10 with another recording
  * --file on the original 30 fps video (not re-timed)
and times every reading.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from types import SimpleNamespace

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
os.chdir(ROOT)
from lib import norm, edit_distance  # noqa: E402
from lipread import app as APP  # noqa: E402
from lipread import enrollment  # noqa: E402

PAD = 4  # frames around a cut word, as in the word tests


def text_of(cid):
    return open(os.path.join("data", "ds", "webcam", cid + ".txt"), encoding="utf-8").read().strip()


def to_app_clip(src, dst, f0=None, f1=None):
    """Video -> the clip the app would have saved: gray, re-timed to 25 fps, mp4v.
    f0/f1: first/last frame on the 25 fps time line (cuts a word out)."""
    cap = cv2.VideoCapture(src)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frames, k = [], 0
    while True:
        ok, img = cap.read()
        if not ok:
            break
        t = k / fps
        if (f0 is None or t >= f0 / 25.0) and (f1 is None or t <= f1 / 25.0):
            frames.append((t, cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)))
        k += 1
    APP.write_clip(APP.retime_to_fps(frames), dst)


def build_profile(name, lib_ids, lib_words, n_words=44):
    prof = enrollment.profile_dir(name)
    clips = os.path.join(prof, "clips")
    os.makedirs(clips, exist_ok=True)
    rows = []
    for k, cid in enumerate(lib_ids):
        p = os.path.join(clips, f"{k + 1:02d}_sentence.mp4")
        if not os.path.exists(p):
            to_app_clip(os.path.join("data", "ds", "webcam", cid + ".mkv"), p)
        rows.append((f"{k + 1:02d}_sentence", p, "x", "sentence", text_of(cid)))
    rng = np.random.default_rng(0)
    for k, i in enumerate(sorted(rng.choice(len(lib_words), min(n_words, len(lib_words)), replace=False))):
        s = lib_words[i]
        p = os.path.join(clips, f"{k + 1:02d}_word.mp4")
        if not os.path.exists(p):
            to_app_clip(os.path.join("data", "ds", "webcam", s["clip"] + ".mkv"), p, s["start"] - PAD, s["end"] + PAD)
        rows.append((f"{k + 1:02d}_word", p, "x", "word", s["word"]))
    with open(os.path.join(prof, "clips.tsv"), "w", encoding="utf-8") as f:
        for r in rows:
            f.write("\t".join(r) + "\n")
    with open(os.path.join(prof, "manifest.tsv"), "w", encoding="utf-8") as f:
        for n, p, _, _, t in rows:
            f.write(f"{name}_{n}\t{p}\t{t}\n")
    open(os.path.join(prof, "done"), "w").close()
    return prof


def args_for(name, word_list=None, weights=None):
    return SimpleNamespace(user=name, phrases=None, templates=None, contacts=None, weights=weights,
                           fast=False, mirror=False, phrase_margin=10, list=word_list)


def timed(fn, *a):
    t = time.time()
    out = fn(*a)
    return out, time.time() - t


def dictation(rec, pairs, tag, log):
    e1 = e2 = n1 = n2 = 0
    times, f10 = [], []
    for a, b in pairs:
        ref = pairs[(a, b)]
        (t1, _), s1 = timed(rec.transcribe, a)
        (t2, _), s2 = timed(rec.again, b)
        (t3, _), s3 = timed(rec.transcribe, b)
        times += [s1, s3]
        f10.append(s2)
        e1 += edit_distance(ref, norm(t1)) + edit_distance(ref, norm(t3))
        n1 += 2 * len(ref)
        e2 += edit_distance(ref, norm(t2))
        n2 += len(ref)
    log(f"  {tag}: one take {100 * e1 / n1:.1f}% words wrong, with F10 (2 takes) {100 * e2 / n2:.1f}%   "
        f"[{np.mean(times):.1f} s per reading, F10 reading {np.mean(f10):.1f} s on average]")


def words(rec, items, tag, log):
    ok1 = ok2 = 0
    times = []
    for path, w, other in items:
        (t1, _), s = timed(rec.transcribe, path)
        times.append(s)
        ok1 += t1.lower() == w
        (t2, _), _ = timed(rec.again, other)
        ok2 += t2.lower() == w
    log(f"  {tag}: one take {100 * ok1 / len(items):.0f}% right, with F10 {100 * ok2 / len(items):.0f}%   "
        f"[{np.mean(times):.1f} s per word]")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("lib_ids")
    ap.add_argument("lib_words")
    ap.add_argument("test_ids")
    ap.add_argument("test_words")
    ap.add_argument("--tune", action="store_true")
    a = ap.parse_args()
    lines = []
    log = lambda s: (print(s, flush=True), lines.append(s))
    lib_ids = [l.strip() for l in open(a.lib_ids) if l.strip()]
    prof = build_profile(a.name, lib_ids, json.load(open(a.lib_words)))
    log(f"profile {prof}: {len(lib_ids)} sentence clips + 44 word clips")

    # test videos as the app would have recorded them
    tdir = os.path.join(prof, "replay_test")
    os.makedirs(tdir, exist_ok=True)
    test = [l.strip() for l in open(a.test_ids) if l.strip()]
    by_text = {}
    for cid in test:
        p = os.path.join(tdir, cid + ".mp4")
        if not os.path.exists(p):
            to_app_clip(os.path.join("data", "ds", "webcam", cid + ".mkv"), p)
        by_text.setdefault(" ".join(norm(text_of(cid))), []).append(p)
    pairs = {(v[0], v[1]): k.split() for k, v in by_text.items() if len(v) >= 2}
    segs = json.load(open(a.test_words))
    wpaths = []
    for n, s in enumerate(segs):
        p = os.path.join(tdir, f"w{n:04d}_{s['word']}.mp4")
        if not os.path.exists(p):
            to_app_clip(os.path.join("data", "ds", "webcam", s["clip"] + ".mkv"), p, s["start"] - PAD, s["end"] + PAD)
        wpaths.append((p, s["word"]))
    items = []
    for i, (p, w) in enumerate(wpaths):
        others = [q for j, (q, x) in enumerate(wpaths) if x == w and j != i]
        if others:
            items.append((p, w, others[0]))
    wl = os.path.join(prof, "replay_list.txt")
    open(wl, "w").write("\n".join(sorted({w for _, w in wpaths})) + "\n")
    log(f"test: {len(pairs)} sentences x 2 takes, {len(items)} word recordings, list of "
        f"{len({w for _, w in wpaths})} words")

    # the setup's sound library (the app does this when the setup ends)
    from lipread.recognizer import Recognizer
    rec0 = Recognizer(reference_clips=[r[1] for r in csv_rows(prof)])
    (_, s) = timed(APP.build_library, a.name, rec0)
    log(f"sound library built in {s:.0f} s")

    if a.tune:
        t = time.time()
        r = subprocess.run([sys.executable, "tools/personalize.py", "auto", os.path.join(prof, "manifest.tsv"),
                            os.path.join(prof, "model.pth")], capture_output=True, text=True)
        out = [l for l in (r.stdout + r.stderr).splitlines() if any(k in l for k in
               ("single words", "epoch", "best", "saved", "Error", "Traceback", "clips"))]
        log(f"personalize auto ({time.time() - t:.0f} s):\n    " + "\n    ".join(out[-8:]))

    log("free dictation (app Recognizer):")
    dictation(rec0, pairs, "untuned", log)
    rec = APP.make_recognizer(args_for(a.name))  # loads model.pth (the blend)
    dictation(rec, pairs, "setup-tuned (model.pth)", log)
    # --file on the original 30 fps video, not re-timed
    e = n = 0
    for cid in test:
        (t1, _) = rec0.transcribe(os.path.join("data", "ds", "webcam", cid + ".mkv"))
        ref = norm(text_of(cid))
        e += edit_distance(ref, norm(t1))
        n += len(ref)
    log(f"  untuned, --file on the original 30 fps videos: one take {100 * e / n:.1f}%")

    log("list mode (app Recognizer, --list):")
    recl0 = Recognizer(word_list=wl, reference_clips=[r[1] for r in csv_rows(prof)])
    words(recl0, items, "untuned", log)
    recl = APP.make_recognizer(args_for(a.name, word_list=wl))  # loads model_full.pth
    words(recl, items, "setup-tuned (model_full.pth)", log)
    open(os.path.join(prof, "replay_report.txt"), "w").write("\n".join(lines) + "\n")


def csv_rows(prof):
    return [l.rstrip("\n").split("\t") for l in open(os.path.join(prof, "clips.tsv"), encoding="utf-8") if l.strip()]


if __name__ == "__main__":
    main()
