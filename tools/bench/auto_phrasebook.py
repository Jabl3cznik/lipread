"""Could the app learn a phrasebook by itself from what the person dictates?

  python tools/bench/phrasebook.py matrix data/cache/base data/bench/nbest_webcam_base.json \
      data/bench/readings_webcam_base.txt data/bench/pb_auto.npz     # scores (once)
  python tools/bench/auto_phrasebook.py data/bench/pb_auto.npz data/bench/nbest_webcam_base.json

Replays each person's webcam clips in recording order (person A: session p1, then p2;
person B: p3). After every clip the text the app typed is remembered; for the next
clips, remembered texts become phrasebook entries (the app's phrasebook rule R1:
magnet-corrected, compared with the free reading plus its language-model score).
Policies: which remembered texts go into the book (all, only confident readings, only
texts typed twice, only texts the person keeps with a key because they were right). The magnet reference of a phrase is its mean score on the same
person's other clips. Prints words wrong for each policy, overall and on the clips
whose sentence had been said before.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib import norm, edit_distance  # noqa: E402

C = 0.1
BONUS, MAGNET, LMW = float(os.environ.get("PB_BONUS", 6.0)), 1.0, 0.3  # recognizer.PHRASE_BONUS / PHRASE_MAGNET / LM_WEIGHT


def key(s):
    return " ".join(norm(s))


def agreement(nb):
    s = np.array([h["score"] for h in nb])
    p = np.exp(s - s.max())
    p /= p.sum()
    k = key(nb[0]["text"])
    return float(sum(pi for pi, h in zip(p, nb) if key(h["text"]) == k))


def main(npz, nbest):
    z = np.load(npz)
    d = json.load(open(nbest))
    ids, phrases, vis = list(z["ids"]), list(z["phrases"]), z["vis"]
    lm = z["lm"]
    pidx = {}
    for j, p in enumerate(phrases):
        pidx.setdefault(key(p), j)
    refs = [d[c]["ref"] for c in ids]
    spk = np.array([c[:2].replace("p2", "p1") for c in ids])
    truth = [pidx[key(r)] for r in refs]
    free = [d[c]["nbest"][0] for c in ids]
    free_vis = np.array([(1 - C) * h["decoder"] + C * h["ctc"] for h in free])
    free_lm = np.array([h["lm"] for h in free])
    conf = np.array([agreement(d[c]["nbest"]) for c in ids])
    # magnet: mean score of each phrase on the same person's other clips (not of that sentence)
    mag = np.zeros_like(vis)
    for i in range(len(ids)):
        m = (spk == spk[i]) & (np.arange(len(ids)) != i) & (np.array(truth) != truth[i])
        mag[i] = vis[m].mean(0)

    policies = {
        "no book (today)": None,
        "every typed text": dict(conf=0.0, times=1),
        "typed with confidence >= 0.5": dict(conf=0.5, times=1),
        "typed with confidence >= 0.7": dict(conf=0.7, times=1),
        "typed twice": dict(conf=0.0, times=2),
        "kept with a key when it was right": dict(conf=0.0, times=1, confirmed=True),
        "oracle: the true earlier sentences": "oracle",
    }
    order = sorted(range(len(ids)), key=lambda i: (spk[i], ids[i]))  # p1 before p2 (both person A)
    for name, pol in policies.items():
        E = W = Er = Wr = typed = typed_right = 0
        per = {}
        for person in ("p1", "p3"):
            memory = {}  # phrase index -> times typed (passing the confidence filter)
            said = set()
            for i in [i for i in order if spk[i] == person]:
                ref = norm(refs[i])
                text = free[i]["text"]
                book = []
                if pol == "oracle":
                    book = sorted(said)
                elif pol:
                    book = sorted(j for j, n in memory.items() if n >= pol["times"])
                if book:
                    b = np.array(book)
                    s = vis[i, b] - MAGNET * mag[i, b]
                    j = b[int(np.argmax(s))]
                    if vis[i, j] + BONUS >= free_vis[i] + LMW * free_lm[i]:
                        text = phrases[j]
                        typed += 1
                        typed_right += key(text) == key(refs[i])
                e = edit_distance(ref, norm(text))
                pe = per.setdefault(person, [0, 0])
                pe[0] += e
                pe[1] += len(ref)
                E += e
                W += len(ref)
                if truth[i] in said:
                    Er += e
                    Wr += len(ref)
                said.add(truth[i])
                if pol and pol != "oracle":
                    # what the app remembers: the typed text, if the reading was confident
                    # (a phrase taken from the book counts as confident)
                    took_book = text != free[i]["text"]
                    if pol.get("confirmed"):
                        ok = key(text) == key(refs[i])  # the person keeps only correct texts
                    else:
                        ok = took_book or conf[i] >= pol["conf"]
                    if ok:
                        jj = pidx.get(key(text))
                        if jj is not None:
                            memory[jj] = memory.get(jj, 0) + 1
        pa, pb = (100 * per[p][0] / per[p][1] for p in ("p1", "p3"))
        print(f"{name:>36}: words wrong {100 * E / W:5.1f}% (A {pa:.1f}, B {pb:.1f}), said before "
              f"{100 * Er / max(Wr, 1):5.1f}% ({Wr} words), new {100 * (E - Er) / (W - Wr):5.1f}% "
              f"| phrases typed {typed}, exactly right {typed_right}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
