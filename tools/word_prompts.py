"""Make a recording script for tuning list mode: every word of the list repeated
N times, in a shuffled order (so the same word is never recorded twice in a row).

  python tools/word_prompts.py words.txt [--times 8] > data/word_prompts.txt
  START.bat --record data/word_prompts.txt

On GRID, tuning on 8 recordings of each letter raised one-take accuracy on the
25 letters from 37% to 57% (all 51 words: 41% -> 82%); see README.
"""
import argparse
import random

ap = argparse.ArgumentParser()
ap.add_argument("words")
ap.add_argument("--times", type=int, default=8, help="recordings of each word (8 or more)")
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
words = list(dict.fromkeys(l.strip() for l in open(a.words, encoding="utf-8") if l.strip() and not l.startswith("#")))
rng = random.Random(a.seed)
out = []
for _ in range(a.times):  # one shuffled round of the whole list at a time
    r = words[:]
    rng.shuffle(r)
    if out and len(r) > 1 and r[0] == out[-1]:
        r[0], r[1] = r[1], r[0]
    out += r
print("\n".join(out))
