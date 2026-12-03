"""Single words cut out of the (silent) webcam sentence clips.

The clips have no sound, so word boundaries come from the lip reader itself: the
known sentence is force-aligned to the CTC output of the untuned model.

  python tools/bench/webcam_words.py cut      <bench_cache> <ids.txt> <segments.json>
  python tools/bench/webcam_words.py tocache  <bench_cache> <segments.json> <personalize_cache> <ids_out.txt>
  python tools/bench/webcam_words.py scores   <bench_cache> <segments.json> <vocab_segments.json> <out.npz> [--weights m.pth]
  python tools/bench/webcam_words.py eval     <out.npz> [--min 2]

scores: every word recording of <segments.json> is scored against the list made of
all distinct words in <vocab_segments.json> (normally the same file).
eval: list mode, one take / magnet / takes fused (other recordings of the same word,
in other sentences), on words that occur at least --min times.
"""
import argparse
import json
import os
import random
import sys

import numpy as np
import torch
from torchaudio.functional import forced_align, merge_tokens

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))
from lib import Models, norm, video_input, ctc_scores  # noqa: E402

PAD = 4


def cut(cache, ids, out):
    torch.set_num_threads(4)
    m = Models(beam=1, load_lm=False)
    segs = []
    for cid in [l.strip() for l in open(ids) if l.strip()]:
        d = torch.load(os.path.join(cache, cid + ".pt"))
        words = norm(d["text"])
        toks = [m.tok(w) for w in words]
        flat = [t for tk in toks for t in tk]
        with torch.no_grad():
            lp = m.model.ctc.log_softmax(d["enc"][None])  # 1,T,C
        T = lp.shape[1]
        if not flat or T < len(flat) * 2:
            continue
        ali, sc = forced_align(lp, torch.tensor([flat], dtype=torch.int32), blank=0)
        spans = merge_tokens(ali[0], sc[0].exp())
        if len(spans) != len(flat):
            continue
        # CTC marks each token with a 1-2 frame spike: a word runs from halfway after the
        # previous word's last spike to halfway before the next word's first spike
        k, peaks = 0, []
        for w, tk in zip(words, toks):
            if tk:
                peaks.append((w, spans[k].start, spans[k + len(tk) - 1].end))
                k += len(tk)
        for i, (w, a, b) in enumerate(peaks):
            lo = (peaks[i - 1][2] + a) // 2 if i else max(a - 6, 0)
            hi = (b + peaks[i + 1][1]) // 2 if i + 1 < len(peaks) else min(b + 6, T)
            segs.append({"clip": cid, "word": w, "start": int(lo), "end": int(max(hi, lo + 1)), "frames": int(T)})
    json.dump(segs, open(out, "w"), indent=0)
    print(f"{len(segs)} word recordings from {len({s['clip'] for s in segs})} clips")


def segment(video, s):
    return video[max(s["start"] - PAD, 0):min(s["end"] + PAD, video.shape[0])]


def tocache(cache, segs, dst, ids_out):
    """word recordings -> tools/personalize.py cache entries (text = the word)."""
    import personalize as P
    torch.set_num_threads(4)
    os.makedirs(dst, exist_ok=True)
    m = Models(beam=1, load_lm=False)
    ids, vids = [], {}
    for n, s in enumerate(json.load(open(segs))):
        cid = f"{s['clip']}_w{n:04d}"
        out = os.path.join(dst, cid + ".pt")
        if not os.path.exists(out):
            if s["clip"] not in vids:
                vids = {s["clip"]: torch.load(os.path.join(cache, s["clip"] + ".pt"))["video"]}
            video = video_input(segment(vids[s["clip"]], s))
            feats = P.frozen_features(m.model, video)
            torch.save({"text": s["word"], "video": video, "feats": feats, "blocks": P.N_TRAINABLE_BLOCKS}, out)
        ids.append(cid)
    open(ids_out, "w").write("\n".join(ids) + "\n")
    print(f"{len(ids)} clips")


def scores(cache, segs, vocab_segs, out, weights=None):
    torch.set_num_threads(4)
    m = Models(beam=1, load_lm=False, weights=weights)
    segs = json.load(open(segs))
    voc = sorted({s["word"] for s in json.load(open(vocab_segs))})
    toks = [m.tok(w) for w in voc]
    S, W, CL, vids = [], [], [], {}
    for n, s in enumerate(segs):
        if s["clip"] not in vids:
            vids = {s["clip"]: torch.load(os.path.join(cache, s["clip"] + ".pt"))["video"]}
        with torch.no_grad():
            enc = m.model.encode(video_input(segment(vids[s["clip"]], s)))
            dec = np.array(m.score(enc, toks, parts=("decoder",))["decoder"])
            ctc = ctc_scores(m.model.ctc.log_softmax(enc[None])[0], toks).numpy()
        S.append(np.stack([dec, ctc]))
        W.append(voc.index(s["word"]) if s["word"] in voc else -1)
        CL.append(s["clip"])
        if n % 50 == 0:
            print(f"[{n + 1}/{len(segs)}]", flush=True)
    np.savez_compressed(out, s=np.array(S, np.float32), w=np.array(W), clip=np.array(CL), voc=np.array(voc))


def ci(p, n):
    h = 1.96 * np.sqrt(max(p * (1 - p), 1e-9) / n)
    return f"{100 * p:.0f}% (+-{100 * h:.0f})"


def evaluate(path, min_count=2, c=0.1, verbose=True):
    z = np.load(path)
    s = (1 - c) * z["s"][:, 0] + c * z["s"][:, 1]
    w, voc = z["w"], list(z["voc"])
    cnt = np.bincount(w[w >= 0], minlength=len(voc))
    keep = [k for k in range(len(voc)) if cnt[k] >= min_count]
    rows = np.where(np.isin(w, keep))[0]
    sv, tv = s[rows], w[rows]  # the list stays all words of the vocabulary
    ref = np.zeros_like(sv)
    for k in keep:
        ref[tv == k] = sv[tv != k].mean(0)
    res = {}
    print(f"{len(rows)} recordings of {len(keep)} words (each said >= {min_count} times), "
          f"list of {len(voc)} words, chance {100 / len(voc):.1f}%")
    for g in (0.0, 1.0):
        acc = (np.argmax(sv - g * ref, 1) == tv).mean()
        res[("one", g)] = acc
        print(f"  one take, magnet {g}: {ci(acc, len(rows))}")
    rng = random.Random(0)
    by = {k: list(np.where(tv == k)[0]) for k in keep}
    for takes in (2, 3):
        for g in (0.0, 1.0):
            ok = tot = 0
            for k, idx in by.items():
                if len(idx) < takes:
                    continue
                for i in idx:
                    others = rng.sample([j for j in idx if j != i], takes - 1)
                    ok += int(np.argmax(sum(sv[j] - g * ref[j] for j in [i] + others)) == k)
                    tot += 1
            if tot:
                res[(takes, g)] = ok / tot
                print(f"  {takes} takes fused, magnet {g}: {ci(ok / tot, tot)}")
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("args", nargs="+")
    ap.add_argument("--weights")
    ap.add_argument("--min", type=int, default=2)
    x = ap.parse_args()
    if x.cmd == "cut":
        cut(*x.args)
    elif x.cmd == "tocache":
        tocache(*x.args)
    elif x.cmd == "scores":
        scores(*x.args, weights=x.weights)
    else:
        evaluate(x.args[0], x.min)
