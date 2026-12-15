"""Own examples through the app's Recognizer (list mode, person A, setup profile angA_0_0).

  python tools/bench/own_examples_app.py [--both]

The 23 test sentences are split in two halves; the word clips cut from one half are
the person's examples, those from the other half are read (all 63 list words are
candidates, as in the app), then the other way round. Compared with list mode
without examples on the same clips. --both: only the words recorded in both halves, so
every list item has examples (the app uses them only then).
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import angle_library as AL  # noqa: E402  (chdirs to the repo)
from lipread import app as APP  # noqa: E402
from lipread import recognizer as R  # noqa: E402


def main():
    _, words = AL.test_clips("A", 0, 0)
    wl = os.path.join("data", "bench", "angle_clips", "A_words.txt")
    sent = [" ".join(AL.norm(AL.text_of(os.path.basename(p).split("_w")[0]))) for p, _ in words]
    order = sorted(set(sent))
    half = [order.index(s) % 2 for s in sent]
    both = "--both" in sys.argv
    if both:  # only words recorded in both halves: every item has examples, as the app requires
        sets = [{w for (_, w), g in zip(words, half) if g == h} for h in (0, 1)]
        keep = sorted(sets[0] & sets[1])
        wl = os.path.join("data", "bench", "angle_clips", "A_words_both.txt")
        open(wl, "w").write("\n".join(keep) + "\n")
        idx = [i for i, (_, w) in enumerate(words) if w in keep]
        words, half = [words[i] for i in idx], [half[i] for i in idx]
        print(f"{len(keep)} words recorded in both halves, {len(words)} clips")
    rec = APP.make_recognizer(AL.args_for("angA_0_0", wl))  # list mode, no examples
    res = {"without": [], "with": []}
    for h in (0, 1):
        ex = {os.path.abspath(p): w for (p, w), g in zip(words, half) if g == h}
        rec.word_examples = rec._examples(wl, ex)
        if not any(rec.word_examples):  # the app needs every item covered; this test reads them anyway
            R.EXAMPLES_FULL_ONLY = False
            rec.word_examples = rec._examples(wl, ex)
        for (p, w), g in zip(words, half):
            if g == h:
                continue
            got = rec.transcribe(p)[0].lower()
            keep, rec.word_examples = rec.word_examples, [[] for _ in rec.word_list]
            plain = rec.transcribe(p)[0].lower()
            rec.word_examples = keep
            has = bool(keep[[x for x, _ in rec.word_list].index(w)]) if w in [x for x, _ in rec.word_list] else False
            res["with"].append([w, got, has])
            res["without"].append([w, plain, has])
    json.dump(res, open("data/bench/own_examples_app" + ("_both" if both else "") + ".json", "w"), indent=0)
    for name in ("without", "with"):
        r = res[name]
        a = sum(g == w for w, g, _ in r) / len(r)
        b = [g == w for w, g, h in r if h]
        print(f"{name:>8} examples: {100 * a:.0f}% of {len(r)} word clips right; "
              f"{100 * sum(b) / len(b):.0f}% of the {len(b)} whose word has an example")


if __name__ == "__main__":
    main()
