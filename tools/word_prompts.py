"""Make a recording script for tuning list mode: every word of the list repeated
N times, in a shuffled order (so the same word is never recorded twice in a row).

  python tools/word_prompts.py words.txt [--times 20] > data/word_prompts.txt
  START.bat --record data/word_prompts.txt

Lists with other ways of writing an item ('b = b | bee | bravo', lipread/resources/spelling.txt): the item
name is prompted, or with --last its last form (there, the spelling word), e.g.
  python tools/word_prompts.py lipread/resources/spelling.txt --times 3 --last > data/spell_prompts.txt
The recordings also count as your own examples (list mode and spelling).

On GRID, tuning on ~22 recordings of each letter raised one-take accuracy on the
25 letters from 37% to 66% (8 recordings: 57%; all 51 words: 41% -> 87%); see README.
"""
import argparse
import random

ap = argparse.ArgumentParser()
ap.add_argument("words")
ap.add_argument("--times", type=int, default=20, help="recordings of each word (8 or more; 20 for look-alike words)")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--last", action="store_true", help="prompt each item's last form ('b = b | bee | bravo' -> bravo)")
a = ap.parse_args()
lines = [l.strip() for l in open(a.words, encoding="utf-8") if l.strip() and not l.startswith("#")]
pick = lambda l: (l.split("=", 1)[1].split("|")[-1] if a.last else l.split("=", 1)[0]).strip() if "=" in l else l
words = list(dict.fromkeys(pick(l) for l in lines))
rng = random.Random(a.seed)
out = []
for _ in range(a.times):  # one shuffled round of the whole list at a time
    r = words[:]
    rng.shuffle(r)
    if out and len(r) > 1 and r[0] == out[-1]:
        r[0], r[1] = r[1], r[0]
    out += r
print("\n".join(out))
