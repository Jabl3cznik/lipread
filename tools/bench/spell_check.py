"""How well does spelling (F7) read YOUR letters? Measured on your own recordings.

  python tools/bench/spell_check.py [--user NAME] [--manifest data/my_recordings/manifest.tsv]
  python tools/bench/spell_check.py --grid s01      # check the tool on GRID letter clips

Record the alphabet first, a few times (Use, step 7):
  tools/word_prompts.py lipread/resources/spelling.txt --times 3 [--last] > data/spell_prompts.txt
  START.bat --record data/spell_prompts.txt
Every recording whose text is a letter or a spelling word (lipread/resources/spelling.txt) is read as the
app would read a new take of it: your other recordings are the own examples and, with
your setup clips, the magnet reference (leave-one-out: the recording itself is not
used). Prints how many were read right, per prompt (e.g. "b" vs "bravo") and in total.
GRID has no spelling words, so this is the way to see how well they work for you.
"""
import argparse
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)
os.chdir(ROOT)
import numpy as np  # noqa: E402
import torch  # noqa: E402


def grid_rows(spk, per=3):
    """GRID letter clips of one speaker as if recorded with --record: `per` of each letter
    (setup split) as recordings; the test split as extra recordings to check."""
    rows, n = [], {}
    for l in open("data/bench/letters/index.tsv"):
        s, sid, letter, _, _, split = l.rstrip("\n").split("\t")
        if s == spk and split in ("setup", "test"):
            k = (letter, split)
            if split == "setup" and n.get(k, 0) >= per:
                continue
            n[k] = n.get(k, 0) + 1
            rows.append((f"data/bench/letters/0_0/{spk}/{sid}.mp4", letter, split))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--user", default="default")
    ap.add_argument("--manifest", default=os.path.join("data", "my_recordings", "manifest.tsv"))
    ap.add_argument("--spelling", default="lipread/resources/spelling.txt")
    ap.add_argument("--weights", help="read with this model (default: the one the app spells with)")
    ap.add_argument("--grid", help="a GRID speaker (tools/bench/letters.py cut): check the tool")
    a = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("BENCH_THREADS", 4)))
    from lipread import enrollment
    import glob
    from lipread import scoring
    from lipread import recognizer as R
    prof = enrollment.profile_dir(a.user)
    # the model the app spells with: spell_model.pth (tuned on your alphabet) if there is one
    weights = a.weights or next((w for w in (os.path.join(prof, "spell_model.pth"), os.path.join(prof, "model.pth"))
                                 if os.path.exists(w)), None)
    if weights and not a.grid and os.path.basename(weights) == "spell_model.pth":
        print("(spell_model.pth was tuned on these recordings: the numbers are optimistic; "
              "record a few more after tuning to check it fairly)")
    rec = R.Recognizer(weights=weights if not a.grid or a.weights else None, frontalize=True)
    items = rec._items(a.spelling)
    names, forms = [w for w, _, _ in items], [t for _, _, t in items]
    key = lambda t: " ".join(t.lower().replace("-", " ").split())
    item_of = {key(f): i for i, (_, fs, _) in enumerate(items) for f in [items[i][0]] + fs}
    if a.grid:
        rows = grid_rows(a.grid)
        setup = []  # GRID speakers have no sound setup
    else:
        rows = []
        for l in open(a.manifest, encoding="utf-8"):
            f = l.rstrip("\n").split("\t")
            if len(f) >= 3 and key(f[2]) in item_of and os.path.exists(f[1]):
                rows.append((f[1], f[2].strip(), "rec"))
        setup = sorted(glob.glob(os.path.join(prof, "clips", "*.mp4")))
    if not rows:
        sys.exit(f"No recordings of letters or spelling words in {a.manifest} - record them first (see the top).")
    print(f"{len(rows)} recordings of {len({key(t) for _, t, _ in rows})} prompts; {len(setup)} setup clips")

    def read(path):
        with torch.no_grad():
            e = rec.encode_file(path)
            sc = np.array(rec._list_scores([e], forms, None))
        e2 = e if e.dim() == 2 else e[0]
        return sc, torch.nn.functional.normalize(e2.float(), dim=-1).numpy()

    clips = [read(p) for p, _, _ in rows]
    setup_sc = [read(p)[0] for p in setup]
    lab = [item_of[key(t)] for _, t, _ in rows]
    res = {}
    for i, ((sc, enc), (_, text, split)) in enumerate(zip(clips, rows)):
        if a.grid and split != "test":
            continue
        others = [j for j in range(len(rows)) if j != i and (not a.grid or rows[j][2] == "setup")]
        ref = np.mean(setup_sc + [clips[j][0] for j in others], 0)
        s = list(sc - R.MAGNET * ref)
        ex = [[clips[j][1] for j in others if lab[j] == k][:R.EXAMPLES_MAX] for k in range(len(names))]
        # (GRID has no w: on GRID it does not count as missing, as in letters.py)
        if all(e for k, e in enumerate(ex) if not (a.grid and names[k] == "w")) or not R.EXAMPLES_FULL_ONLY:
            exs = [(-min(scoring.dtw_distance(enc, x) for x in e)) if e else None for e in ex]
            s = rec._with_examples(s, exs)
        got = names[int(np.argmax(s))]
        r = res.setdefault(text.lower(), [0, 0])
        r[0] += got == names[lab[i]]
        r[1] += 1
    tot = [sum(v[0] for v in res.values()), sum(v[1] for v in res.values())]
    one = [sum(v[0] for k, v in res.items() if len(k) == 1), sum(v[1] for k, v in res.items() if len(k) == 1)]
    word = [tot[0] - one[0], tot[1] - one[1]]
    for k in sorted(res, key=lambda k: (len(k) > 1, k)):
        print(f"  {k:>10}: {res[k][0]}/{res[k][1]}")
    for name, (k, n) in (("letter names", one), ("spelling words", word), ("all", tot)):
        if n:
            p = k / n
            h = 1.96 * math.sqrt(p * (1 - p) / n)
            print(f"{name:>15}: {100 * p:.0f}% right ({k}/{n}, +-{100 * h:.0f})")


if __name__ == "__main__":
    main()
