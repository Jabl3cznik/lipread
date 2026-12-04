"""Would a bonus for words the person has typed before help? (a personal vocabulary)

  python tools/bench/vocab_cache.py data/bench/nbest_webcam_base.json

Replays each person's clips in recording order (A: p1 then p2; B: p3). Each guess in a
clip's 40-best list is re-scored with  bonus * (number of its words the app typed earlier
for this person). "typed" = the app's top reading of the earlier clips (no correction),
or the true sentence (as if the person fixed every mistake). Words in a short stop list
(the, a, i, you, ...) get no bonus. Prints words wrong for each bonus, overall and on
clips whose sentence had not been said before (the bonus must not harm new sentences).
"""
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib import norm, edit_distance  # noqa: E402

STOP = set("a an the i you he she it we they me my your to of and is are am be do in on at for that this".split())


def words(t):
    return [w for w in re.findall(r"[a-z']+", t.lower()) if w not in STOP]


def run(d, bonus, source):
    out = {}
    for person in [("p1", "p2"), ("p3",)]:
        ids = sorted([c for c in d if c.split("_")[0] in person],
                     key=lambda c: (person.index(c.split("_")[0]), c))
        known, said = set(), set()
        for c in ids:
            nb = d[c]["nbest"]
            best = max(nb, key=lambda h: h["score"] + bonus * sum(w in known for w in words(h["text"])))
            ref = d[c]["ref"]
            k = " ".join(norm(ref))
            out[c] = (best["text"], k in said)
            said.add(k)
            typed = max(nb, key=lambda h: h["score"])["text"] if source == "app" else ref
            known.update(words(typed))
    return out


def wer(d, out, cond):
    e = n = 0
    for c, (t, rep) in out.items():
        if cond(c, rep):
            r = norm(d[c]["ref"])
            e += edit_distance(r, norm(t))
            n += len(r)
    return 100 * e / max(n, 1)


def main(path):
    d = json.load(open(path))
    for source in ["app", "true"]:
        for bonus in [0, 0.5, 1, 2, 3, 4]:
            out = run(d, bonus, source)
            print(f"typed={source:4s} bonus {bonus:3}: all {wer(d, out, lambda c, r: True):.1f}%"
                  f"  A {wer(d, out, lambda c, r: c[:2] != 'p3'):.1f}%  B {wer(d, out, lambda c, r: c[:2] == 'p3'):.1f}%"
                  f"  | new sentences {wer(d, out, lambda c, r: not r):.1f}%  repeated {wer(d, out, lambda c, r: r):.1f}%")


if __name__ == "__main__":
    main(sys.argv[1])
