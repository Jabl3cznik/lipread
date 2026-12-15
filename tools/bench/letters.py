"""Single letters from every angle, through the app's own reader.

  python tools/bench/letters.py cut                       # GRID videos -> letter clips + index
  python tools/bench/letters.py render <yaw,pitch> [setup] # turned letter clips (test split; setup too with 'setup')
  python tools/bench/letters.py refs                       # 44 whole sentences per speaker (stand-in setup clips)
  python tools/bench/letters.py read <model> <yaw,pitch> [setup|refs] [--speakers s01,s02]
  python tools/bench/letters.py tune <spk> [--per 20]       # tools/personalize.py auto on the speaker's letters
  python tools/bench/letters.py summary [--speakers dev|test|all]

Data: GRID (full-face videos, 25 fps, from the Hugging Face copy ceaglex/VisualTTS_GRID,
word timings from SilentSpeak/EGCLLC) in data/ds/grid_full. Every GRID sentence has one
letter (a-z without w) as its 4th word ("set blue at F two now"), 40 per letter per
speaker. A letter clip is the letter's frames +- PAD, cut from the sentence, so it is a
letter said inside a short sentence, not on its own (likely harder: the neighbours show).

cut: per sentence, the letter +- CONTEXT frames is kept (gray, written as the app writes
its clips) for rendering, with the letter's position. Per speaker and letter (fixed seed):
20 occurrences "setup" (the person's own recordings: examples, tuning), 10 "test".
render: the test (and setup) clips turned to <yaw,pitch> (face_turn.Turner on the context
clip), then cut to the letter +- PAD; 0,0 is the real recording, only cut.
read: every clip read by Recognizer.encode_file (turn check on, as the app) with <model>
("base" = untuned; "<spk>:<path to weights>" for a person's tuned model); its list score
for every spelling form (FORMS + NATO) and its normalized encoder output are cached in
data/cache/letters/<model>/<angle>/ - the arms of the summary only re-score these, with
the app's arithmetic (scores added over takes, magnet, own examples by DTW).
"""
import json
import os
import random
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)
os.chdir(ROOT)
import torch  # noqa: E402

GRID = "data/ds/grid_full"
OUT = "data/bench/letters"
CACHE = "data/cache/letters"
SPEAKERS = ["s01", "s02", "s04", "s07", "s10", "s11", "s15", "s20"]
DEV = ["s02", "s11"]                      # weights and choices are made on these only
TEST = [s for s in SPEAKERS if s not in DEV]
CONTEXT, PAD = 15, 4
N_SETUP, N_TEST = 20, 10
LETTERS = list("abcdefghijklmnopqrstuvwxyz")
# written forms of each letter's name (the model reads text, and a letter on its own is
# rare in its training transcripts)
FORMS = {
    "a": "a|ay", "b": "b|bee|be", "c": "c|see|sea", "d": "d|dee", "e": "e|ee", "f": "f|ef|eff",
    "g": "g|gee", "h": "h|aitch", "i": "i|eye|aye", "j": "j|jay", "k": "k|kay", "l": "l|el|ell",
    "m": "m|em", "n": "n|en", "o": "o|oh|owe", "p": "p|pee|pea", "q": "q|queue|cue", "r": "r|are|ar",
    "s": "s|ess|es", "t": "t|tee|tea", "u": "u|you", "v": "v|vee", "w": "w|double you", "x": "x|ex",
    "y": "y|why", "z": "z|zed|zee",
}
NATO = {"a": "alpha|alfa", "b": "bravo", "c": "charlie", "d": "delta", "e": "echo", "f": "foxtrot",
        "g": "golf", "h": "hotel", "i": "india", "j": "juliett|juliet", "k": "kilo", "l": "lima",
        "m": "mike", "n": "november", "o": "oscar", "p": "papa", "q": "quebec", "r": "romeo",
        "s": "sierra", "t": "tango", "u": "uniform", "v": "victor", "w": "whiskey", "x": "x-ray|xray",
        "y": "yankee", "z": "zulu"}
ALL_FORMS = list(dict.fromkeys(f for d in (FORMS, NATO) for l in LETTERS for f in d[l].split("|")))
# Letter NAMES that look the same on the lips (the sound that differs is made behind the
# lips): bee/pee; see/dee/ee/gee/tee/zee; you/queue; ess/ex; ay/aitch/jay/kay; eye/why; el/en
LOOK_ALIKE = [set("bp"), set("cdegtz"), set("qu"), set("sx"), set("ahjk"), set("iy"), set("ln")]
ANGLES = ["0,0", "30,0", "-30,0", "45,0", "0,20", "0,-20"]


def akey(a):
    return a.replace(",", "_")


def index():
    rows = [l.rstrip("\n").split("\t") for l in open(os.path.join(OUT, "index.tsv")) if l.strip()]
    return [dict(spk=r[0], id=r[1], letter=r[2], s=int(r[3]), e=int(r[4]), split=r[5]) for r in rows]


# -- cut -----------------------------------------------------------------------------
def cmd_cut():
    import cv2
    from lipread import app as APP
    from lipread.recognizer import read_frames
    rows = []
    for spk in SPEAKERS:
        vdir = os.path.join(GRID, "videos_25fps_mpg", spk)
        adir = os.path.join(GRID, "GRID_alignments", "s" + str(int(spk[1:])), "align")
        odir = os.path.join(OUT, "context", spk)
        os.makedirs(odir, exist_ok=True)
        found = []
        for f in sorted(os.listdir(vdir)):
            sid = f.split("_")[1].split(".")[0]
            ap = os.path.join(adir, sid + ".align")
            if not os.path.exists(ap):
                continue
            words = [l.split() for l in open(ap) if l.strip()]
            words = [(int(a) // 1000, int(b) // 1000, w) for a, b, w in words if w != "sil" and w != "sp"]
            if len(words) != 6 or len(words[3][2]) != 1:
                continue
            a, b, letter = words[3]
            found.append((sid, letter, a, b, os.path.join(vdir, f)))
        rng = random.Random(0)
        by = {}
        for x in found:
            by.setdefault(x[1], []).append(x)
        split = {}
        for letter, xs in by.items():
            rng.shuffle(xs)
            for k, x in enumerate(xs):
                split[x[0]] = "setup" if k < N_SETUP else "test" if k < N_SETUP + N_TEST else "spare"
        for sid, letter, a, b, path in found:
            out = os.path.join(odir, sid + ".mp4")
            v = read_frames(path)
            lo, hi = max(0, a - CONTEXT), min(len(v), b + CONTEXT + 1)
            if not os.path.exists(out):
                APP.write_clip([cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in v[lo:hi]], out)
            rows.append([spk, sid, letter, a - lo, b - lo - 1, split[sid]])
        print(f"{spk}: {len(found)} letters, " + ", ".join(f"{k} {sum(1 for x in found if split[x[0]] == k)}"
                                                         for k in ("setup", "test")), flush=True)
    with open(os.path.join(OUT, "index.tsv"), "w") as f:
        for r in rows:
            f.write("\t".join(map(str, r)) + "\n")


def cmd_refs():
    """44 whole sentences per speaker (not used as letter clips) - stand-ins for the
    person's setup recordings, which the magnet correction uses."""
    import shutil
    rows = index()
    used = {(r["spk"], r["id"]) for r in rows if r["split"] in ("setup", "test")}
    for spk in SPEAKERS:
        odir = os.path.join(OUT, "refs", spk)
        os.makedirs(odir, exist_ok=True)
        spare = sorted(r["id"] for r in rows if r["spk"] == spk and (spk, r["id"]) not in used)
        random.Random(1).shuffle(spare)
        for sid in spare[:44]:
            src = os.path.join(GRID, "videos_25fps_mpg", spk, f"{spk}_{sid}.mpg")
            dst = os.path.join(odir, sid + ".mpg")
            if not os.path.exists(dst):
                shutil.copy(src, dst)
        print(spk, len(os.listdir(odir)))


def setup_per():
    return int(sys.argv[sys.argv.index("--setup-per") + 1]) if "--setup-per" in sys.argv else None


def first_setup(rows, per):
    """Only the first `per` setup recordings of each letter per speaker (test rows kept)."""
    if per is None:
        return rows
    n, out = {}, []
    for r in rows:
        if r["split"] == "setup":
            k = (r["spk"], r["letter"])
            if n.get(k, 0) >= per:
                continue
            n[k] = n.get(k, 0) + 1
        out.append(r)
    return out


# -- render --------------------------------------------------------------------------
def clip_path(angle, r):
    return os.path.join(OUT, akey(angle), r["spk"], r["id"] + ".mp4")


def cmd_render(angle, with_setup, speakers):
    import cv2
    from lipread import app as APP
    from lipread import face_turn
    from lipread.recognizer import read_frames
    y, p = (float(x) for x in angle.split(","))
    rows = [r for r in index() if r["spk"] in speakers and (r["split"] == "test" or (with_setup and r["split"] == "setup"))]
    rows = first_setup(rows, setup_per())
    fails, t0 = 0, time.time()
    for k, r in enumerate(rows):
        out = clip_path(angle, r)
        if os.path.exists(out) or os.path.exists(out + ".fail"):
            continue
        os.makedirs(os.path.dirname(out), exist_ok=True)
        frames = [cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in read_frames(os.path.join(OUT, "context", r["spk"], r["id"] + ".mp4"))]
        if y or p:
            try:
                frames = face_turn.Turner(frames).render(y, p)
            except ValueError as e:
                open(out + ".fail", "w").write(str(e))
                fails += 1
                continue
        APP.write_clip(frames[max(0, r["s"] - PAD):r["e"] + PAD + 1], out)
        if k % 200 == 0:
            print(f"  {angle}: {k + 1}/{len(rows)} ({time.time() - t0:.0f} s)", flush=True)
    print(f"{angle}: {len(rows)} clips, {fails} without a face to turn")


# -- read ----------------------------------------------------------------------------
def recognizer_for(model):
    from lipread.recognizer import Recognizer
    weights = None if model == "base" else model.split(":", 1)[1]
    return Recognizer(weights=weights, frontalize=True)


def model_tag(model):
    return model.split(":", 1)[0]


def cmd_read(model, angle, what, speakers):
    from lipread import recognizer as R
    torch.set_num_threads(int(os.environ.get("BENCH_THREADS", 4)))
    rec = recognizer_for(model)
    toks = [rec.tok(f) for f in ALL_FORMS]
    assert all(toks), [f for f, t in zip(ALL_FORMS, toks) if not t]
    if what == "refs":
        jobs = [(os.path.join(OUT, "refs", s, f), f"refs_{s}_{f[:-4]}") for s in speakers
                for f in sorted(os.listdir(os.path.join(OUT, "refs", s)))]
    else:
        split = "setup" if what == "setup" else "test"
        rows = first_setup([r for r in index() if r["spk"] in speakers and r["split"] == split], setup_per())
        jobs = [(clip_path(angle, r), f"{r['spk']}_{r['id']}") for r in rows]
    cdir = os.path.join(CACHE, model_tag(model), akey(angle))
    os.makedirs(cdir, exist_ok=True)
    t0, n = time.time(), 0
    for k, (path, key) in enumerate(jobs):
        cp = os.path.join(cdir, key + ".pt")
        if os.path.exists(cp):
            continue
        if not os.path.exists(path):
            if os.path.exists(path + ".fail"):  # no face to turn: the app could not read it either
                torch.save({"fail": "no clip (face not found when turning)"}, cp)
            else:
                pass  # not rendered yet: read on a later run
            continue
        try:
            with torch.no_grad():
                enc = rec.encode_file(path)
                sc = rec._video([enc], toks)
            e2 = enc if enc.dim() == 2 else enc[0]
            torch.save({"sc": torch.tensor(sc), "enc": torch.nn.functional.normalize(e2.float(), dim=-1).half(),
                        "yaw": getattr(rec, "last_yaw", None)}, cp)
        except Exception as ex:
            torch.save({"fail": f"{type(ex).__name__}: {str(ex)[:80]}"}, cp)
        n += 1
        if n % 200 == 0:
            print(f"  {model_tag(model)} {angle} {what}: {k + 1}/{len(jobs)} ({(time.time() - t0) / n:.2f} s/clip)", flush=True)
    left = sum(1 for p, k in jobs if not os.path.exists(os.path.join(cdir, k + ".pt")))
    print(f"{model_tag(model)} {angle} {what}: {len(jobs)} clips" + (f", {left} not rendered yet" if left else " done"))


def tuned_path(spk, per):
    return os.path.join(OUT, "models", f"{spk}_t{per}", "model.pth")


def cmd_tune(spk, per, runs=None):
    """The speaker records each letter `per` times (setup split, straight on) and tunes
    with the app's own tuning: `tools/personalize.py auto` (word list: full strength)."""
    import subprocess
    out = tuned_path(spk, per)
    if os.path.exists(out):
        print(out, "exists")
        return
    os.makedirs(os.path.dirname(out), exist_ok=True)
    man = os.path.join(os.path.dirname(out), "manifest.tsv")
    n = {}
    with open(man, "w") as f:
        for r in index():
            if r["spk"] == spk and r["split"] == "setup" and n.get(r["letter"], 0) < per:
                n[r["letter"]] = n.get(r["letter"], 0) + 1
                f.write(f"{spk}_{r['id']}\t{os.path.abspath(clip_path('0,0', r))}\t{r['letter']}\n")
    t0 = time.time()
    extra = ["--runs", str(runs)] if runs else []  # (the app: 3 runs averaged; 1 to save time)
    subprocess.run([sys.executable, "tools/personalize.py", "auto", man, out] + extra, check=True)
    print(f"{spk}: tuned on {sum(n.values())} letter recordings in {(time.time() - t0) / 60:.0f} min")


# -- summary -------------------------------------------------------------------------
_LOADED = {}


def load(model, angle, key):
    p = os.path.join(CACHE, model, akey(angle), key + ".pt")
    if p not in _LOADED:
        d = torch.load(p) if os.path.exists(p) else None
        if d is not None and "enc" in d:
            d["np"] = d["enc"].float().numpy()
            d["key"] = p
        _LOADED[p] = d
    return _LOADED[p]


def items_for(kind):
    """[(letter, [form indexes])]"""
    pos = {f: i for i, f in enumerate(ALL_FORMS)}
    if kind == "plain":   # the bare letter only (what --list does today)
        return [(l, [pos[l]]) for l in LETTERS]
    if kind == "forms":
        return [(l, [pos[f] for f in FORMS[l].split("|")]) for l in LETTERS]
    if kind == "nato":
        return [(l, [pos[f] for f in NATO[l].split("|")]) for l in LETTERS]
    if kind == "forms+nato":  # the spelling list: a letter's name or its NATO word
        return [(l, [pos[f] for f in (FORMS[l] + "|" + NATO[l]).split("|")]) for l in LETTERS]
    raise ValueError(kind)


def item_scores(sc, items, how="max"):
    out = []
    for _, idx in items:
        v = sc[idx]
        out.append(float(v.max()) if how == "max" else float(torch.logsumexp(v, 0)))
    return np.array(out)


_DTW = {}


def dtw(q, x):
    """q, x: cached clips (dicts); distances memoised (several arms use the same pairs)."""
    from lipread import scoring
    k = (q["key"], x["key"])
    if k not in _DTW:
        _DTW[k] = scoring.dtw_distance(q["np"], x["np"])
    return _DTW[k]


def z(v):
    v = np.asarray(v, float)
    return (v - v.mean()) / (v.std() or 1.0)


def wilson(k, n):
    if n == 0:
        return (0, 0)
    p, zz = k / n, 1.96
    d = 1 + zz * zz / n
    c = (p + zz * zz / (2 * n)) / d
    h = zz * np.sqrt(p * (1 - p) / n + zz * zz / (4 * n * n)) / d
    return (100 * (c - h), 100 * (c + h))


class Arm:
    """One way of choosing the letter: items, form pooling, magnet reference, examples."""

    def __init__(self, name, items="plain", how="max", magnet=None, magnet_w=1.0, examples=0, ex_w=1.0,
                 same_angle=False):
        self.same_angle = same_angle  # the person's letter recordings made at the test angle
        self.name, self.items, self.how = name, items_for(items), how
        self.magnet, self.magnet_w, self.examples, self.ex_w = magnet, magnet_w, examples, ex_w


def choose(arm, takes, ref, exs):
    """takes: cached dicts of the same letter; returns the letter picked (app arithmetic)."""
    sc = sum(item_scores(t["sc"], arm.items, arm.how) for t in takes)
    if ref is not None:
        sc = sc - arm.magnet_w * len(takes) * ref
    if arm.examples and exs is not None:
        ex = [-sum(min(dtw(q, x) for x in exs[l]) for q in takes) / len(takes) if exs[l] else None for l, _ in arm.items]
        m = np.mean([x for x in ex if x is not None])  # w (not in GRID): the average, as the app does
        sc = z(sc) + arm.ex_w * z([m if x is None else x for x in ex])
    return arm.items[int(np.argmax(sc))][0]


def cmd_summary(speakers, models=("base",), angles=ANGLES, arms=None, out_json=None):
    rows = index()
    res = {}
    for model in models:
        for angle in angles:
            test = [r for r in rows if r["spk"] in speakers and r["split"] == "test"]
            first = next((r for r in test if load(model.replace("{spk}", r["spk"]), angle, f"{r['spk']}_{r['id']}") is not None), None)
            if first is None:  # ("{spk}" in a model name: each speaker's own tuned model)
                continue
            have = sorted({r["spk"] for r in test if load(model.replace("{spk}", r["spk"]), angle, f"{r['spk']}_{r['id']}") is not None})
            for arm in arms or default_arms():
                stat = {1: [0, 0], 2: [0, 0], 3: [0, 0]}
                fails, conf = 0, {}
                for spk in have:
                    m = model.replace("{spk}", spk)
                    rec_angle = angle if arm.same_angle else "0,0"
                    ref = magnet_ref(arm, m, spk, rec_angle)
                    exs = examples_for(arm, m, spk, rec_angle)
                    by = {}
                    for r in test:
                        if r["spk"] == spk:
                            d = load(m, angle, f"{spk}_{r['id']}")
                            if d is None:
                                continue
                            by.setdefault(r["letter"], []).append(d)
                    for letter, ds in by.items():
                        ok = [d for d in ds if "sc" in d]
                        fails += len(ds) - len(ok)
                        for d in ds:
                            if "sc" not in d:
                                stat[1][1] += 1  # counted as wrong: the reader could not read it
                        for d in ok:
                            got = choose(arm, [d], ref, exs)
                            stat[1][0] += got == letter
                            stat[1][1] += 1
                            conf[(letter, got)] = conf.get((letter, got), 0) + 1
                        for k in (2, 3):  # F10: k recordings of the same letter read together
                            for j in range(0, len(ok) - k + 1, k):
                                got = choose(arm, ok[j:j + k], ref, exs)
                                stat[k][0] += got == letter
                                stat[k][1] += 1
                key = f"{model}|{angle}|{arm.name}"
                errs = sum(n for (a, b), n in conf.items() if a != b)
                alike = sum(n for (a, b), n in conf.items() if a != b and any(a in g and b in g for g in LOOK_ALIKE))
                res[key] = {k: stat[k] for k in stat}
                res[key].update(fails=fails, look_alike_errors=alike, errors=errs,
                                confusions=sorted(((f"{a}->{b}", n) for (a, b), n in conf.items() if a != b),
                                                  key=lambda x: -x[1])[:12])
                s1, s2, s3 = (100 * stat[k][0] / max(1, stat[k][1]) for k in (1, 2, 3))
                lo, hi = wilson(*stat[1])
                print(f"{model:>9} {angle:>6} {arm.name:<30} one take {s1:5.1f}% [{lo:.0f}-{hi:.0f}]  "
                      f"2 takes {s2:5.1f}%  3 takes {s3:5.1f}%  | n={stat[1][1]} fail={fails} "
                      f"look-alike {alike}/{errs} errors" + (f" ({len(have)} speakers)" if len(have) != len(speakers) else ""), flush=True)
    if out_json:
        json.dump(res, open(out_json, "w"), indent=0)
    return res


_REF, _EX = {}, {}


def magnet_ref(arm, model, spk, rec_angle="0,0"):
    """'setup': the speaker's 44 stand-in setup sentences (as the app's magnet);
    'prior': other people's letter clips (the dev speakers' setup split; for a dev speaker
    the other dev speaker's)."""
    if arm.magnet is None:
        return None
    k = (arm.magnet, model, spk, id(arm.items), arm.how, arm.examples, rec_angle)
    if k not in _REF:
        if arm.magnet in ("setup", "setup+own"):
            ds = [load(model, "0,0", f"refs_{spk}_{f[:-4]}") for f in sorted(os.listdir(os.path.join(OUT, "refs", spk)))]
        else:
            ds = []
        if arm.magnet in ("own", "setup+own"):  # the person's own letter recordings are reference clips too
            n = {}
            for r in index():
                if r["spk"] == spk and r["split"] == "setup" and n.get(r["letter"], 0) < max(arm.examples, 3):
                    n[r["letter"]] = n.get(r["letter"], 0) + 1
                    ds.append(load(model, rec_angle, f"{spk}_{r['id']}"))
        if arm.magnet in ("setup", "own", "setup+own"):
            pass
        else:
            others = [s for s in DEV if s != spk]
            ds = [load(model, "0,0", f"{r['spk']}_{r['id']}") for r in index() if r["spk"] in others and r["split"] == "setup"]
        ds = [d for d in ds if d is not None and "sc" in d]
        _REF[k] = np.mean([item_scores(d["sc"], arm.items, arm.how) for d in ds], 0) if ds else None
    return _REF[k]


def examples_for(arm, model, spk, rec_angle="0,0"):
    """The first `arm.examples` setup recordings of each letter (recorded straight on)."""
    if not arm.examples:
        return None
    k = (model, spk, arm.examples, rec_angle)
    if k not in _EX:
        ex = {l: [] for l in LETTERS}
        for r in index():
            if r["spk"] == spk and r["split"] == "setup" and len(ex[r["letter"]]) < arm.examples:
                d = load(model, rec_angle, f"{spk}_{r['id']}")
                if d is not None and "enc" in d:
                    ex[r["letter"]].append(d)
        _EX[k] = ex if all(ex[l] for l in LETTERS if l != "w") else None
    return _EX[k]


def default_arms():
    return [Arm("list (today)"), Arm("list + setup magnet", magnet="setup"),
            Arm("forms"), Arm("forms + setup magnet", "forms", magnet="setup"),
            Arm("examples-3", examples=3), Arm("setup magnet + examples-3", magnet="setup", examples=3)]


def speakers_arg(default):
    if "--speakers" in sys.argv:
        v = sys.argv[sys.argv.index("--speakers") + 1]
        return {"dev": DEV, "test": TEST, "all": SPEAKERS}.get(v, v.split(","))
    return default


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "cut":
        cmd_cut()
    elif cmd == "refs":
        cmd_refs()
    elif cmd == "render":
        cmd_render(sys.argv[2], "setup" in sys.argv[3:], speakers_arg(SPEAKERS))
    elif cmd == "read":
        what = sys.argv[4] if len(sys.argv) > 4 and sys.argv[4] in ("setup", "refs") else "test"
        cmd_read(sys.argv[2], sys.argv[3], what, speakers_arg(SPEAKERS))
    elif cmd == "tune":
        per = int(sys.argv[sys.argv.index("--per") + 1]) if "--per" in sys.argv else 20
        runs = int(sys.argv[sys.argv.index("--runs") + 1]) if "--runs" in sys.argv else None
        cmd_tune(sys.argv[2], per, runs)
    elif cmd == "summary":
        cmd_summary(speakers_arg(TEST), out_json=os.path.join("data", "bench", "letters.json"))


def final_arms():
    """The arms reported in the README (chosen on the dev speakers)."""
    return [Arm("today: list + setup magnet", magnet="setup"),
            Arm("forms + setup magnet", "forms", magnet="setup"),
            Arm("alphabet x3 (magnet + examples)", "forms", magnet="setup+own", examples=3),
            Arm("alphabet x10", "forms", magnet="setup+own", examples=10),
            Arm("spelling list, alphabet x3", "forms+nato", magnet="setup+own", examples=3)]
