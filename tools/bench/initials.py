"""Lips + first letters: the person also types the first letter of every word.

  python tools/bench/initials.py [--limit N]

For the 238 webcam clips (encoder output cached in data/cache/base), the beam search is
run with the letter rule (Recognizer.nbest_with_letters): every word must start with the
typed letter. Variants: all first letters; only the number of words ('?' per word).
Compared with the free reading (data/bench/nbest_webcam_base.json) and with picking the
best fitting guess among the free reading's 40 best. Readings saved to
data/bench/initials.json.
"""
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)
os.chdir(ROOT)
import torch  # noqa: E402
from lib import norm, edit_distance  # noqa: E402

OUT = "data/bench/initials.json"


def initials(words):
    return "".join(w[0] for w in words)


def main():
    torch.set_num_threads(int(os.environ.get("BENCH_THREADS", 4)))
    from recognizer import Recognizer
    rec = Recognizer()
    d = json.load(open("data/bench/nbest_webcam_base.json"))
    ids = sorted(d)
    if "--limit" in sys.argv:
        ids = ids[:int(sys.argv[sys.argv.index("--limit") + 1])]
    res = json.load(open(OUT)) if os.path.exists(OUT) else {}
    for n, c in enumerate(ids):
        if c in res:
            continue
        enc = torch.load(f"data/cache/base/{c}.pt")["enc"]
        ref = norm(d[c]["ref"])
        r = {"ref": d[c]["ref"]}
        t = time.time()
        r["letters"] = rec.nbest_with_letters(enc, initials(ref))[0][0]
        r["count"] = rec.nbest_with_letters(enc, "?" * len(ref))[0][0]
        r["seconds"] = (time.time() - t) / 2
        res[c] = r
        json.dump(res, open(OUT, "w"), indent=0)
        print(f"[{n + 1}/{len(ids)}] {c}: {r['letters']} | {r['ref']}", flush=True)
    report(d, res)


def report(d, res):
    rows = {"free reading": lambda c: max(d[c]["nbest"], key=lambda h: h["score"])["text"],
            "free 40 best, first fitting": None,
            "number of words typed ('?' each)": lambda c: res[c]["count"],
            "first letter of every word typed": lambda c: res[c]["letters"]}
    for name, f in rows.items():
        e = n = ex = 0
        for c in res:
            ref = norm(d[c]["ref"])
            if f is None:
                nb = sorted(d[c]["nbest"], key=lambda h: -h["score"])
                fit = [h for h in nb if initials(norm(h["text"])) == initials(ref)]
                hyp = (fit or nb)[0]["text"]
            else:
                hyp = f(c)
            er = edit_distance(ref, norm(hyp))
            e += er
            n += len(ref)
            ex += er == 0
        print(f"{name:36s} words wrong {100 * e / n:5.1f}%  exact sentences {100 * ex / len(res):3.0f}%")
    print(f"({len(res)} clips; {sum(r['seconds'] for r in res.values()) / len(res):.1f} s per search)")


if __name__ == "__main__":
    main()
