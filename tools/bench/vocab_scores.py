"""Score every word of a vocabulary on every cached clip (for single-word experiments).

Usage:
  python tools/bench/vocab_scores.py <cache_dir> <ids.txt> <out_prefix> [--vocab-size 50000] [--extra words.txt]

Writes <out_prefix>.npz with
  words (V,), zipf (V,), lm (V,)             - clip independent
  ids (N,), refs (N,), dec (N,V), ctc (N,V)  - per clip
"""
import argparse
import os
import re
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib import Models, ctc_scores  # noqa: E402


def build_vocab(n, extra=()):
    from wordfreq import top_n_list, zipf_frequency
    words = [w for w in top_n_list("en", n) if re.fullmatch(r"[a-z][a-z']*", w)]
    words += [w for w in extra if w not in set(words)]
    return words, np.array([zipf_frequency(w, "en") for w in words], dtype=np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cache")
    ap.add_argument("ids")
    ap.add_argument("out")
    ap.add_argument("--vocab-size", type=int, default=50000)
    ap.add_argument("--extra")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--shortlist", type=int, default=600)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    extra = [l.strip().lower() for l in open(args.extra)] if args.extra else []
    words, zipf = build_vocab(args.vocab_size, extra)
    m = Models(beam=1)
    toks = [m.tok(w) for w in words]
    keep = [i for i, t in enumerate(toks) if t]
    words, zipf, toks = [words[i] for i in keep], zipf[keep], [toks[i] for i in keep]
    print(f"vocab {len(words)} words", flush=True)
    lm_cache = f"{args.out}_lm_{len(words)}.npy"
    if os.path.exists(lm_cache):
        lm = np.load(lm_cache)
    else:  # clip independent: computed once
        t = time.time()
        lm = np.array(m.score(torch.zeros(1, 1, 768), toks, parts=("lm",), batch=512)["lm"], dtype=np.float32)
        np.save(lm_cache, lm)
        print(f"LM scores for the vocabulary: {time.time() - t:.0f}s", flush=True)
    ids = [l.strip() for l in open(args.ids) if l.strip()]
    dec = np.full((len(ids), len(words)), -1e4, np.float32)  # -1e4 = not on the shortlist
    ctc = np.zeros_like(dec)
    refs = []
    for n, cid in enumerate(ids):
        t = time.time()
        d = torch.load(os.path.join(args.cache, cid + ".pt"))
        refs.append(d["text"])
        with torch.no_grad():
            lp = m.model.ctc.log_softmax(d["enc"].unsqueeze(0))[0]
            ctc[n] = torch.cat([ctc_scores(lp, toks[s:s + 20000]) for s in range(0, len(toks), 20000)]).numpy()
        # shortlist: best by CTC alone, and by CTC + language model + word frequency
        pri = ctc[n] + 0.3 * lm + 1.0 * zipf
        short = np.union1d(np.argsort(-ctc[n])[:args.shortlist // 2], np.argsort(-pri)[:args.shortlist // 2])
        dec[n, short] = m.score(d["enc"], [toks[i] for i in short], parts=("decoder",), batch=256)["decoder"]
        truth = d["text"].lower()
        rank = int((ctc[n] > ctc[n][words.index(truth)]).sum()) if truth in words else -1
        print(f"[{n + 1}/{len(ids)}] {cid} {truth}: in shortlist {truth in [words[i] for i in short]}, "
              f"CTC rank {rank}, {time.time() - t:.1f}s", flush=True)
    np.savez_compressed(args.out, words=np.array(words), zipf=zipf, lm=lm, ids=np.array(ids),
                        refs=np.array(refs), dec=dec, ctc=ctc)


if __name__ == "__main__":
    main()
