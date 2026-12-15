"""Does a person's sound library know which words will look alike for them?

  python tools/bench/library_test.py webcam <bench_cache> <library_pool.ids> <words.npz> <out_prefix>
  python tools/bench/library_test.py grid   <speaker_dir> <order.txt> <words.npz> <out_prefix>

Builds the library from the person's setup-like sentences (44 sentences chosen to cover
every sound, from the pool; never the test clips), predicts how alike every pair of list
words looks (sound_library.word_distance), and compares with the confusions the current
--list (untuned, magnet) actually made on that person's word recordings (words.npz from
webcam_words.py / grid_words.py). Same check with the textbook look-alike groups.
Writes <out_prefix>.png (the library picture) and <out_prefix>.txt (the library report).
"""
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
from lib import Models, video_input  # noqa: E402
from soundlib import pick_library  # noqa: E402
from lipread import sound_library as SL  # noqa: E402


def confusions(npz, vocab=None):
    z = np.load(npz)
    s = 0.9 * z["s"][:, 0] + 0.1 * z["s"][:, 1]
    w = z["w"]
    voc = list(z["voc"]) if "voc" in z else vocab
    keep = w >= 0
    s, w = s[keep], w[keep]
    ref = np.zeros_like(s)
    for k in set(w.tolist()):
        ref[w == k] = s[w != k].mean(0)
    pred = np.argmax(s - ref, 1)
    V = len(voc)
    C = np.zeros((V, V))
    for t, p in zip(w, pred):
        C[t, p] += 1
    n = np.bincount(w, minlength=V)
    return voc, C, n, (pred == w).mean()


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def compare(lib, voc, C, n, log):
    pairs, rate, dp, dg = [], [], [], []
    for i in range(len(voc)):
        for j in range(i + 1, len(voc)):
            if n[i] + n[j] == 0:
                continue
            a, b = SL.word_distance(lib, voc[i], voc[j]), SL.generic_distance(voc[i], voc[j])
            if a is None or b is None:
                continue
            pairs.append((voc[i], voc[j]))
            rate.append((C[i, j] + C[j, i]) / (n[i] + n[j]))
            dp.append(a)
            dg.append(b)
    rate, dp, dg = map(np.array, (rate, dp, dg))
    tot = rate.sum()
    log(f"{len(pairs)} word pairs, {int((rate > 0).sum())} of them confused at least once")
    res = {}
    rng = np.random.default_rng(0)
    for name, d in (("personal library", dp), ("textbook groups", dg + 1e-6 * rng.random(len(dg))),
                    ("random", rng.random(len(dp)))):
        order = np.argsort(d)
        k = max(1, len(d) // 20)
        caught = rate[order[:k]].sum() / tot
        rho = spearman(-d, rate)
        res[name] = (rho, caught)
        log(f"  {name:16s}: rank correlation with confusions {rho:+.2f}; the 5% most alike pairs "
            f"({k}) hold {100 * caught:.0f}% of all confusions")
    top = np.argsort(dp)[:8]
    log("  most alike for this person: " + ", ".join(f"{pairs[t][0]}/{pairs[t][1]} ({100 * rate[t]:.0f}% confused)"
                                                    for t in top))
    return res


def main():
    kind, a1, a2, npz, out = sys.argv[1:6]
    torch.set_num_threads(4)
    m = Models(beam=1, load_lm=False)
    entries = []
    if kind == "webcam":
        pool = [l.strip() for l in open(a2) if l.strip()]
        rows = [(c, torch.load(os.path.join(a1, c + ".pt"))["text"]) for c in pool]
        lib_rows, cover = pick_library(rows)
        for c, _ in lib_rows:
            d = torch.load(os.path.join(a1, c + ".pt"))
            entries.append((d["video"], d["enc"], d["text"]))
        voc, C, n, acc = confusions(npz)
    else:
        from grid_prep import list_clips, load_roi
        from grid_words import VOC
        clips = list_clips(a1, a2)[400:600]  # tuning range, never the 400 test sentences
        rows = []
        for p in clips:
            base = os.path.basename(p).split("_")[0]
            words = [l.split()[2] for l in open(os.path.join(a1, "align", base + ".align")) if l.split()[2] not in ("sil", "sp")]
            rows.append((p, " ".join(words)))
        lib_rows, cover = pick_library(rows)
        for p, t in lib_rows:
            v = load_roi(p, 64)
            with torch.no_grad():
                enc = m.model.encode(video_input(v))
            entries.append((v, enc, t))
        voc, C, n, acc = confusions(npz, VOC)
    lib = SL.build(entries, m.model, m.tok)
    lines = []
    log = lambda s: (print(s), lines.append(s))
    log(f"library from {len(entries)} sentences, {len(lib)} of 39 sounds seen")
    log(f"current --list on this person's words: {100 * acc:.0f}% right")
    compare(lib, voc, C, n, log)
    SL.picture(lib, out + ".png")
    open(out + ".txt", "w", encoding="utf-8").write("\n".join(lines) + "\n\n" + SL.report(lib))
    print(SL.report(lib))


if __name__ == "__main__":
    main()


def prune_test(lib, npz, vocab, k, log, seeds=20):
    """List-design check: drop k words, chosen from the most alike pairs, and measure the
    accuracy of the current --list (untuned, magnet) on the remaining words."""
    z = np.load(npz)
    s = 0.9 * z["s"][:, 0] + 0.1 * z["s"][:, 1]
    w = z["w"]
    voc = list(z["voc"]) if "voc" in z else vocab

    def acc(keep):
        keep = sorted(keep)
        rows = np.isin(w, keep)
        sv, tv = s[rows][:, keep], np.array([keep.index(x) for x in w[rows]])
        ref = np.zeros_like(sv)
        for j in range(len(keep)):
            ref[tv == j] = sv[tv != j].mean(0)
        return (np.argmax(sv - ref, 1) == tv).mean()

    def greedy(dist):
        keep = set(range(len(voc)))
        while len(keep) > len(voc) - k:
            best = min(((dist(voc[i], voc[j]), j) for i in keep for j in keep if i < j
                        and dist(voc[i], voc[j]) is not None))
            keep.discard(best[1])
        return keep

    full = acc(range(len(voc)))
    pers = acc(greedy(lambda a, b: SL.word_distance(lib, a, b)))
    rng = np.random.default_rng(0)
    gen = np.mean([acc(greedy(lambda a, b, r=rng.random(): (SL.generic_distance(a, b) or 9) + 1e-3 * hash((a, b, r)) % 997 / 997))
                   for _ in range(5)])
    rnd = np.mean([acc(set(rng.choice(len(voc), len(voc) - k, replace=False).tolist())) for _ in range(seeds)])
    log(f"list of {len(voc)}: {100 * full:.0f}% right; after replacing {k} words chosen by the personal library "
        f"{100 * pers:.0f}%, by textbook groups {100 * gen:.0f}%, at random {100 * rnd:.0f}%")
