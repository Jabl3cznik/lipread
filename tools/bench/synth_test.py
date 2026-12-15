"""List words built from the sound library instead of recorded (sound_library.word_clip).

  python tools/bench/synth_test.py make    <bench_cache> <library.ids> <words.npz> <personalize_cache> <ids_out> [--k 10]
  python tools/bench/synth_test.py predict <bench_cache> <library.ids> <words.npz> [--k 5]

make:    k built clips of every word of the list in words.npz (from webcam_words.py), written
         as tools/personalize.py cache entries (text = the word).
predict: how well the untuned lip reader reads the built clips, and whether the confusions
         among built clips predict the confusions on the person's real recordings.
"""
import argparse
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
from lib import Models, video_input, ctc_scores  # noqa: E402
from lipread import sound_library as SL  # noqa: E402
from library_test import confusions  # noqa: E402


def streams(m, cache, lib_ids):
    ids = [l.strip() for l in open(lib_ids) if l.strip()]
    ents = [(d["video"], d["enc"], d["text"]) for d in (torch.load(os.path.join(cache, c + ".pt")) for c in ids)]
    return SL.phone_streams(ents, m.model, m.tok)


def make(cache, lib_ids, npz, dst, ids_out, k):
    import personalize as P
    torch.set_num_threads(4)
    m = Models(beam=1, load_lm=False)
    st = streams(m, cache, lib_ids)
    voc = list(np.load(npz)["voc"])
    rng = np.random.default_rng(0)
    os.makedirs(dst, exist_ok=True)
    ids, missing = [], []
    for w in voc:
        for j in range(k):
            clip = SL.word_clip(st, w, rng)
            if clip is None:
                missing.append(w)
                break
            cid = f"synth_{w.replace(chr(39), '')}_{j}"
            video = video_input(clip)
            torch.save({"text": w, "video": video, "feats": P.frozen_features(m.model, video),
                        "blocks": P.N_TRAINABLE_BLOCKS}, os.path.join(dst, cid + ".pt"))
            ids.append(cid)
    open(ids_out, "w").write("\n".join(ids) + "\n")
    print(f"{len(ids)} built clips of {len(voc) - len(missing)} words; could not build: {missing}")


def predict(cache, lib_ids, npz, k):
    torch.set_num_threads(4)
    m = Models(beam=1, load_lm=False)
    st = streams(m, cache, lib_ids)
    voc, C, n, acc = confusions(npz)
    toks = [m.tok(w) for w in voc]
    rng = np.random.default_rng(1)
    S, W = [], []
    for i, w in enumerate(voc):
        for _ in range(k):
            clip = SL.word_clip(st, w, rng)
            if clip is None:
                break
            with torch.no_grad():
                enc = m.model.encode(video_input(clip))
                dec = np.array(m.score(enc, toks, parts=("decoder",))["decoder"])
                ctc = ctc_scores(m.model.ctc.log_softmax(enc[None])[0], toks).numpy()
            S.append(0.9 * dec + 0.1 * ctc)
            W.append(i)
    S, W = np.array(S), np.array(W)
    ref = np.zeros_like(S)
    for i in set(W.tolist()):
        ref[W == i] = S[W != i].mean(0)
    pred = np.argmax(S - ref, 1)
    print(f"untuned lip reader on built clips: {100 * (pred == W).mean():.0f}% right "
          f"(on the person's real recordings: {100 * acc:.0f}%)")
    # predicted confusion of each pair = how often built clips of one were read as the other
    P = np.zeros((len(voc), len(voc)))
    for t, p in zip(W, pred):
        P[t, p] += 1
    cnt = np.bincount(W, minlength=len(voc))
    rate, prd = [], []
    for i in range(len(voc)):
        for j in range(i + 1, len(voc)):
            if n[i] + n[j] and cnt[i] + cnt[j]:
                rate.append((C[i, j] + C[j, i]) / (n[i] + n[j]))
                # ties broken by the score margin between the two words
                marg = np.mean(np.r_[S[W == i][:, j] - S[W == i][:, i], S[W == j][:, i] - S[W == j][:, j]])
                prd.append((P[i, j] + P[j, i]) / (cnt[i] + cnt[j]) + 1e-3 * marg)
    rate, prd = np.array(rate), np.array(prd)
    kk = max(1, len(rate) // 20)
    caught = rate[np.argsort(-prd)[:kk]].sum() / rate.sum()
    print(f"the 5% of word pairs most mixed up among built clips hold {100 * caught:.0f}% of the real mix-ups")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("args", nargs="+")
    ap.add_argument("--k", type=int, default=10)
    x = ap.parse_args()
    if x.cmd == "make":
        make(*x.args, k=x.k)
    else:
        predict(*x.args, k=x.k)
