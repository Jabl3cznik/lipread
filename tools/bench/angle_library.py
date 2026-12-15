"""Facing the camera from an angle, after the setup (the person's sound library).

  python tools/bench/angle_library.py setup <A|B> <yaw,pitch> [--no-turn-back]
  python tools/bench/angle_library.py read <out.json> <A|B> <yaw,pitch> <none|straight|same|same_raw>
  python tools/bench/angle_library.py summary <out.json>

setup: makes profile data/profiles/ang<P>_<yaw>_<pitch> (suffix _raw with --no-turn-back)
the way the app's setup does - the person's 44 library sentences and 44 library words
(the same ones as tools/bench/replay.py), but with the face turned to <yaw,pitch>
(face_turn.py re-render; 0,0 = the real recordings) - and tunes it with
`tools/personalize.py auto` (blend for dictation, full-strength copy for list mode).

read: the person's test clips turned to <yaw,pitch>, written as the app writes its clips,
read with the app's Recognizer (int8, face turned back when >= 25 deg, no learned phrases):
  none      no setup: untuned model, list mode without the magnet reference
  straight  setup recorded straight on (profile ang<P>_0_0), used at this angle
  same      setup recorded at this same angle (profile ang<P>_<yaw>_<pitch>)
  same_raw  as same, tuned without turning the setup faces back (the old tuning)
Person A: one take and F10 (23 sentences x 2 takes), list words (the 63 test words, one
take and F10 with another recording). Person B: one take (23 sentences).
"""
import json
import os
import subprocess
import sys
import time
from types import SimpleNamespace

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)
os.chdir(ROOT)
import torch  # noqa: E402
from lib import norm, edit_distance  # noqa: E402
import turn_face as T  # noqa: E402
from lipread import app as APP  # noqa: E402
from lipread import enrollment  # noqa: E402

PAD = 4  # frames around a cut word, as in the word tests
PERSONS = {
    "A": dict(lib="data/bench/libA.ids", lib_words="data/bench/ww_libA.json",
              test="data/bench/A_test.ids", test_words="data/bench/ww_A_test.json"),
    "B": dict(lib="data/bench/libB.ids", lib_words="data/bench/ww_libB.json",
              test="data/bench/B_test.ids", test_words=None),
}


def ids(path):
    return [l.strip() for l in open(path) if l.strip()]


def text_of(cid):
    return open(f"data/ds/webcam/{cid}.txt", encoding="utf-8").read().strip()


def angle(s):
    y, p = (int(v) for v in s.split(","))
    return y, p


def profile_name(person, y, p, raw=False):
    return f"ang{person}_{y}_{p}" + ("_raw" if raw else "")


class Renderer:
    """Turned versions of a clip, rendered once per clip."""

    def __init__(self, y, p):
        self.y, self.p, self.cache = y, p, {}

    def frames(self, cid):
        if cid not in self.cache:
            self.cache = {cid: T.Turner(T.read_app_frames(f"data/ds/webcam/{cid}.mkv")).render(self.y, self.p)}
        return self.cache[cid]


def cut(frames, s):
    return frames[max(0, s["start"] - PAD):s["end"] + PAD + 1]


# -- setup ---------------------------------------------------------------------
def cmd_setup(person, y, p, raw):
    cfg = PERSONS[person]
    name = profile_name(person, y, p, raw)
    prof = enrollment.profile_dir(name)
    clips = os.path.join(prof, "clips")
    os.makedirs(clips, exist_ok=True)
    if os.path.exists(os.path.join(prof, "model_full.pth")):
        print(f"{name}: already tuned")
        return
    t0 = time.time()
    # the same recordings as replay.build_profile: all library sentences, 44 library words
    lib_words = json.load(open(cfg["lib_words"]))
    rng = np.random.default_rng(0)
    picked = [lib_words[i] for i in sorted(rng.choice(len(lib_words), min(44, len(lib_words)), replace=False))]
    rows = []
    jobs = [(f"{k + 1:02d}_sentence", cid, None, text_of(cid)) for k, cid in enumerate(ids(cfg["lib"]))]
    jobs += [(f"{k + 1:02d}_word", s["clip"], s, s["word"]) for k, s in enumerate(picked)]
    jobs.sort(key=lambda j: j[1])  # render each source clip once
    r = Renderer(y, p)
    for n, cid, seg, text in jobs:
        path = os.path.join(clips, n + ".mp4")
        if not os.path.exists(path):
            try:
                f = r.frames(cid)
            except ValueError as e:  # no face mesh: the setup would have asked to record it again
                print(f"  skip {n} ({cid}): {e}")
                continue
            APP.write_clip(cut(f, seg) if seg else f, path)
        rows.append((n, path, text))
    rows.sort()
    with open(os.path.join(prof, "clips.tsv"), "w", encoding="utf-8") as f:
        for n, path, text in rows:
            f.write(f"{n}\t{path}\tx\t{'word' if n.endswith('word') else 'sentence'}\t{text}\n")
    with open(os.path.join(prof, "manifest.tsv"), "w", encoding="utf-8") as f:
        for n, path, text in rows:
            f.write(f"{name}_{n}\t{path}\t{text}\n")
    open(os.path.join(prof, "done"), "w").close()
    print(f"{name}: {len(rows)} setup clips rendered ({time.time() - t0:.0f} s)", flush=True)
    t0 = time.time()
    cmd = [sys.executable, "tools/personalize.py", "auto", os.path.join(prof, "manifest.tsv"),
           os.path.join(prof, "model.pth")] + (["--no-turn-back"] if raw else [])
    out = subprocess.run(cmd, capture_output=True, text=True)
    lines = (out.stdout + out.stderr).splitlines()
    turned = sum("turned back to the front" in l for l in lines)
    keep = [l for l in lines if any(k in l for k in ("best val", "saved", "Error", "Traceback", "single words"))]
    print(f"{name}: tuned in {time.time() - t0:.0f} s, {turned} setup clips turned back\n    "
          + "\n    ".join(keep[-6:]), flush=True)
    if out.returncode:
        sys.exit(f"personalize failed for {name}")


# -- read ----------------------------------------------------------------------
def test_clips(person, y, p):
    """Test clips (sentences and words) turned to y,p, written once per angle."""
    cfg = PERSONS[person]
    d = os.path.join("data", "bench", "angle_clips", f"{person}_{y}_{p}")
    os.makedirs(d, exist_ok=True)
    segs = json.load(open(cfg["test_words"])) if cfg["test_words"] else []
    r = Renderer(y, p)
    sent, words = {}, []
    for cid in ids(cfg["test"]):
        path = os.path.join(d, cid + ".mp4")
        if not os.path.exists(path):
            try:
                APP.write_clip(r.frames(cid), path)
            except ValueError as e:  # no face mesh: counted as read wrong
                print(f"  cannot turn {cid}: {e}")
                sent[cid] = None
                continue
        sent[cid] = path
        for n, s in enumerate(x for x in segs if x["clip"] == cid):
            wp = os.path.join(d, f"{cid}_w{n:02d}_{s['word']}.mp4")
            if not os.path.exists(wp):
                f = cut(r.frames(cid), s)
                if len(f) < 3:
                    continue
                APP.write_clip(f, wp)
            words.append((wp, s["word"]))
    return sent, words


def args_for(name, word_list=None):
    return SimpleNamespace(user=name, phrases=None, templates=None, contacts=None, weights=None,
                           fast=False, mirror=False, phrase_margin=10, list=word_list,
                           no_turn_back=False, full_precision=False, no_learn=True)


def cmd_read(out_path, person, y, p, arm, profile=None):
    """profile: read with this profile instead of the one the arm names (other tests)."""
    from lipread.recognizer import Recognizer
    torch.set_num_threads(int(os.environ.get("BENCH_THREADS", 4)))
    key = f"{arm}|{y},{p}|{person}"
    res = json.load(open(out_path)) if os.path.exists(out_path) else {}
    if key in res and res[key].get("done"):
        print(key, "done already")
        return
    t0 = time.time()
    sent, words = test_clips(person, y, p)
    wl = os.path.join("data", "bench", "angle_clips", f"{person}_words.txt")
    open(wl, "w").write("\n".join(sorted({w for _, w in words})) + "\n")
    if profile:
        rec = APP.make_recognizer(args_for(profile))
        recl = APP.make_recognizer(args_for(profile, wl)) if words else None
    elif arm == "none":
        rec, recl = Recognizer(frontalize=True), (Recognizer(word_list=wl, frontalize=True) if words else None)
    else:
        name = profile_name(person, *((0, 0) if arm == "straight" else (y, p)), raw=arm == "same_raw")
        if not os.path.exists(os.path.join(enrollment.profile_dir(name), "model_full.pth")):
            sys.exit(f"profile {name} is not tuned yet: run setup first")
        rec = APP.make_recognizer(args_for(name))
        recl = APP.make_recognizer(args_for(name, wl)) if words else None

    def read(r, path, again=False):
        if path is None:
            return ""
        try:
            return (r.again(path) if again else r.transcribe(path))[0]
        except Exception as e:  # face tracker / crop failure
            print("   read failed:", type(e).__name__, str(e)[:80], flush=True)
            return ""

    R = {"clips": {}, "words": []}
    by_text = {}
    for cid in sent:
        by_text.setdefault(" ".join(norm(text_of(cid))), []).append(cid)
    for cids in by_text.values():
        a = cids[0]
        R["clips"][a] = {"ref": text_of(a), "hyp": read(rec, sent[a])}
        if len(cids) >= 2:
            b = cids[1]
            R["clips"][a]["f10"] = read(rec, sent[b], again=True)
            R["clips"][b] = {"ref": text_of(b), "hyp": read(rec, sent[b])}
        for c in cids[2:]:
            R["clips"][c] = {"ref": text_of(c), "hyp": read(rec, sent[c])}
    for i, (path, w) in enumerate(words):
        other = next((q for j, (q, x) in enumerate(words) if x == w and j != i), None)
        h1 = read(recl, path).lower()
        h2 = read(recl, other, again=True).lower() if other else None
        R["words"].append([w, h1, h2])
    R["done"] = True
    R["seconds"] = time.time() - t0
    res = json.load(open(out_path)) if os.path.exists(out_path) else {}
    res[key] = R
    json.dump(res, open(out_path, "w"), indent=0)
    print(line(key, R), flush=True)


def line(key, R):
    e = n = ef = nf = 0
    for r in R["clips"].values():
        ref = norm(r["ref"])
        e += edit_distance(ref, norm(r["hyp"]))
        n += len(ref)
        if "f10" in r:
            ef += edit_distance(ref, norm(r["f10"]))
            nf += len(ref)
    s = f"{key:>22}: one take {100 * e / max(n, 1):5.1f}%"
    if nf:
        s += f", F10 {100 * ef / nf:5.1f}%"
    if R["words"]:
        w1 = np.mean([h1 == w for w, h1, _ in R["words"]])
        w2 = [h2 == w for w, _, h2 in R["words"] if h2 is not None]
        s += f", list words {100 * w1:3.0f}% (F10 {100 * np.mean(w2):3.0f}%)"
    return s


def cmd_summary(out_path):
    res = json.load(open(out_path))
    for key in sorted(res, key=lambda k: (k.split("|")[2], k.split("|")[1], k.split("|")[0])):
        print(line(key, res[key]))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "setup":
        cmd_setup(sys.argv[2], *angle(sys.argv[3]), "--no-turn-back" in sys.argv)
    elif cmd == "read":
        cmd_read(sys.argv[2], sys.argv[3], *angle(sys.argv[4]), sys.argv[5])
    elif cmd == "summary":
        cmd_summary(sys.argv[2])
