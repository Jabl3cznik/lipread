"""Learned phrases through the app's Recognizer (person A).

  python tools/bench/learned_check.py

A's 46 test clips are 23 sentences x 2 takes. All first takes are read, then all
second takes, with learned phrases on (every typed text remembered, as the app does)
and off. Reference clips: A's library clips (libA.ids, none of them test clips).
Prints words wrong for first and second takes and how often a learned text was typed.
"""
import collections
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)
os.chdir(ROOT)
import torch  # noqa: E402
from lib import norm, edit_distance  # noqa: E402


def main():
    torch.set_num_threads(int(os.environ.get("BENCH_THREADS", 4)))
    from lipread.recognizer import Recognizer
    ids = [l.strip() for l in open("data/bench/A_test.ids") if l.strip()]
    ref = {c: open(f"data/ds/webcam/{c}.txt", encoding="utf-8").read().strip() for c in ids}
    seen, first, second = set(), [], []
    for c in ids:
        (second if norm(ref[c]) and " ".join(norm(ref[c])) in seen else first).append(c)
        seen.add(" ".join(norm(ref[c])))
    refs = [f"data/ds/webcam/{l.strip()}.mkv" for l in open("data/bench/libA.ids") if l.strip()]
    tmp = tempfile.mkdtemp()
    for learn in (True, False):
        rec = Recognizer(reference_clips=refs, learned=os.path.join(tmp, f"learned{learn}.txt") if learn else None)
        err = collections.Counter()
        words = collections.Counter()
        used = collections.Counter()
        for part, clips in (("first", first), ("second", second)):
            for c in clips:
                if learn and rec._learn_thread:
                    rec._learn_thread.join()  # in the app the reference is ready seconds later
                text, _ = rec.transcribe(f"data/ds/webcam/{c}.mkv")
                if learn:
                    rec.learn(text)
                used[part, rec.source] += 1
                err[part] += edit_distance(norm(ref[c]), norm(text))
                words[part] += len(norm(ref[c]))
                print(learn, part, c, rec.source, text, "|", ref[c], flush=True)
        print(f"learned {'on ' if learn else 'off'}: first takes {100 * err['first'] / words['first']:.1f}%, "
              f"second takes {100 * err['second'] / words['second']:.1f}%  "
              f"(learned text typed: first {used['first', 'learned']}, second {used['second', 'learned']} "
              f"of {len(second)})", flush=True)


if __name__ == "__main__":
    main()
