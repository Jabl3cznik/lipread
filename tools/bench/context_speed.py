"""How long the context re-ranking adds to a reading, and how much memory the text model takes.

  python tools/bench/context_speed.py [--model Qwen/Qwen2.5-1.5B] [--int8] [--threads 4] [--n 40]

Loads context.Scorer (the app's code) and scores the best 10 guesses of the first n webcam
clips after a one-line prompt from the other person, as the app does after each reading.
Prints the load time, the memory the model added (resident set size) and the time per reading.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from lipread import context as C  # noqa: E402


def rss_gb():
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith("VmRSS"):
                return int(line.split()[1]) / 1e6
    return float("nan")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=C.MODEL)
    ap.add_argument("--int8", action="store_true")
    ap.add_argument("--bf16", action="store_true")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--top", type=int, default=C.TOP, help="guesses re-ranked per reading")
    a = ap.parse_args()
    C.TOP = a.top
    import torch
    torch.set_num_threads(a.threads)
    d = json.load(open("data/bench/nbest_webcam_base.json"))
    ctx = json.load(open("data/bench/context/contexts.json"))
    before = rss_gb()
    t = time.time()
    sc = C.Scorer(a.model, int8=a.int8, bf16=a.bf16)
    load = time.time() - t
    sc.score("Other person: Hello.\nMe:", ["HELLO"])  # warm up
    mem = rss_gb() - before
    secs = []
    for c in sorted(d)[:a.n]:
        cands = list(dict.fromkeys(h["text"] for h in d[c]["nbest"]))[:C.TOP]
        prompt = C.make_prompt([tuple(x) for x in ctx[c]["partner_q"]][-C.PARTNER_LINES:])
        t = time.time()
        sc.score(prompt, cands)
        secs.append(time.time() - t)
    print(f"{a.model}{' int8' if a.int8 else ''}{' bf16' if a.bf16 else ''}, {a.threads} threads: load {load:.0f} s, "
          f"memory +{mem:.1f} GB (peak process {rss_gb():.1f} GB), per reading {np.median(secs):.2f} s "
          f"median ({np.percentile(secs, 90):.2f} s at the 90th percentile), {C.TOP} guesses")
