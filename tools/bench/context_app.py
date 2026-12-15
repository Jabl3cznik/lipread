"""--listen under real conditions: a tuned reader, and the other person's line heard by Whisper.

  python tools/bench/context_app.py tts                       # their lines spoken + room noise
  python tools/bench/context_app.py whisper [--model base.en] # written down as the app does
  python tools/bench/context_app.py read <untuned|tuned> [--int8]
  python tools/bench/context_app.py eval

tts: the hand-written lines (tools/bench/partner_lines.tsv) spoken by a local voice
(facebook/mms-tts-eng), with a short room echo and pink noise at 20 dB and 10 dB below the
voice (fixed seeds; data/bench/partner_audio/).
whisper: each version written down by listen.Listener.transcribe (the app's settings:
int8, voice detection, its confidence filter); Whisper's WER on the lines, the share it
dropped, seconds per line.
read: the 69 test clips (person A 23 sentences x 2 takes, person B 23; held out from the
profiles' tuning), mouth crops as tools/bench/fast_check.py, read with the app's
Recognizer (untuned, or tuned: the profiles angA_0_0 / angB_0_0) and context.Scorer (the
app's text model). One take for every clip, F10 for A's pairs. Each reading is re-ranked
with the other person's line: written (hand), heard by Whisper at 20 / 10 dB, or another
sentence's line (wrong). The 10 guesses, their scores and the text model's scores are kept,
so eval can also refit the weights.
eval: WER per reader, context and person; 95% intervals (paired bootstrap) against no
context; the app's weights and weights fit on the other person.
"""
import argparse
import json
import os
import random
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path[:0] = [HERE, ROOT]
os.chdir(ROOT)
from lib import norm, edit_distance  # noqa: E402

AUDIO = "data/bench/partner_audio"
LINES = os.path.join(HERE, "partner_lines.tsv")
OUT = "data/bench/context_app"
SNRS = (20, 10)
CONTEXTS = ["hand", "whisper20", "whisper10", "wrong"]


def lines():
    return dict(l.rstrip("\n").split("\t") for l in open(LINES, encoding="utf-8") if l.strip() and not l.startswith("#"))


def wrong_lines(L):
    """Another sentence's line, the same fixed shuffle as context_test.py partner_h."""
    sents = sorted(L)
    rng = random.Random(3)
    perm = sents[:]
    while any(L[a] == L[b] for a, b in zip(perm, sents)):
        rng.shuffle(perm)
    return {s: L[w] for s, w in zip(sents, perm)}


def key(text):
    return " ".join(norm(text))


# -- the other person's voice ---------------------------------------------------------
def pink(n, rng):
    """Pink (1/f) noise, unit power."""
    f = np.fft.rfftfreq(n)
    spec = (rng.standard_normal(len(f)) + 1j * rng.standard_normal(len(f))) / np.sqrt(np.maximum(f, 1 / n))
    x = np.fft.irfft(spec, n)
    return x / np.sqrt(np.mean(x ** 2))


def room(x, rng, rate=16000, rt60=0.35):
    """A short room echo: the voice convolved with exponentially decaying noise."""
    n = int(rate * rt60)
    t = np.arange(n) / rate
    ir = rng.standard_normal(n) * np.exp(-6.9 * t / rt60) * 0.3
    ir[0] = 1.0
    y = np.convolve(x, ir)[:len(x) + n // 2]
    return y / (np.max(np.abs(y)) + 1e-9) * 0.5


def cmd_tts():
    import torch
    from transformers import AutoTokenizer, VitsModel
    os.makedirs(AUDIO, exist_ok=True)
    tok = AutoTokenizer.from_pretrained("facebook/mms-tts-eng")
    tts = VitsModel.from_pretrained("facebook/mms-tts-eng").eval()
    rate = tts.config.sampling_rate
    assert rate == 16000, rate
    L = sorted(set(lines().values()))
    t0 = time.time()
    for i, q in enumerate(L):
        path = os.path.join(AUDIO, f"{i:03d}.npz")
        if os.path.exists(path):
            continue
        torch.manual_seed(i)
        with torch.no_grad():
            wav = tts(**tok(q, return_tensors="pt")).waveform[0].numpy().astype(np.float64)
        rng = np.random.default_rng(i)
        wav = np.concatenate([np.zeros(rate // 2), room(wav, rng), np.zeros(rate // 2)])  # pauses around it
        out = {"clean": wav.astype(np.float32), "text": q}
        sig = np.sqrt(np.mean(wav[np.abs(wav) > 0.01] ** 2))
        for snr in SNRS:
            noise = pink(len(wav), rng) * sig / 10 ** (snr / 20)
            out[f"snr{snr}"] = np.clip(wav + noise, -1, 1).astype(np.float32)
        np.savez_compressed(path, **out)
    json.dump(L, open(os.path.join(AUDIO, "lines.json"), "w"), indent=0)
    print(f"{len(L)} lines spoken ({time.time() - t0:.0f} s)")


def cmd_whisper(model):
    from lipread.listen import Listener
    L = json.load(open(os.path.join(AUDIO, "lines.json")))
    lis = Listener(lambda t: None, model=model).load()
    res, errs, words, dropped, secs = {}, {}, {}, {}, {}
    for snr in ("clean",) + tuple(f"snr{s}" for s in SNRS):
        res[snr] = {}
        e = n = d = 0
        tt = []
        for i, q in enumerate(L):
            a = np.load(os.path.join(AUDIO, f"{i:03d}.npz"))[snr]
            t = time.time()
            heard = lis.transcribe(a)
            tt.append(time.time() - t)
            res[snr][q] = heard
            e += edit_distance(norm(q), norm(heard))
            n += len(norm(q))
            d += not heard.strip()
        errs[snr], dropped[snr], secs[snr] = 100 * e / n, 100 * d / len(L), float(np.median(tt))
        print(f"{model} {snr:>6}: WER {errs[snr]:5.1f}%  dropped {dropped[snr]:4.1f}%  "
              f"{secs[snr]:.2f} s per line", flush=True)
    os.makedirs(OUT, exist_ok=True)
    json.dump({"heard": res, "wer": errs, "dropped": dropped, "seconds": secs},
              open(os.path.join(OUT, f"whisper_{model}.json"), "w"), indent=1)
    for q in L[:8]:
        print(f"  {q!r}\n    10 dB: {res['snr10'][q]!r}")


# -- readings ---------------------------------------------------------------------------
def text_of(c):
    return open(f"data/ds/webcam/{c}.txt", encoding="utf-8").read().strip()


def cmd_read(reader, int8):
    import torch
    from lipread import context as C
    from lipread.recognizer import Recognizer
    from fast_check import clips, CROPS
    torch.set_num_threads(int(os.environ.get("BENCH_THREADS", 4)))
    A, B, pairs = clips()
    L = {key(s): q for s, q in lines().items()}
    W = {key(s): q for s, q in wrong_lines(lines()).items()}
    heard = json.load(open(os.path.join(OUT, "whisper_base.en.json")))["heard"]
    ctx_line = {"hand": lambda k: L[k], "wrong": lambda k: W[k],
                "whisper20": lambda k: heard["snr20"][L[k]], "whisper10": lambda k: heard["snr10"][L[k]]}
    sc = C.Scorer(C.MODEL, int8=int8)
    rec_log = {}
    real_score = sc.score

    def spy_score(prompt, guesses):
        t = time.time()
        lp = real_score(prompt, guesses)
        rec_log.update(lp=lp, sec=time.time() - t, guesses=list(guesses))
        return lp

    sc.score = spy_score
    out = {"one": {}, "f10": {}}
    for person, ids in (("A", A), ("B", B)):
        weights = f"data/profiles/ang{person}_0_0/model.pth" if reader == "tuned" else None
        rec = Recognizer(weights=weights, int8=True)
        ctx = C.Context(partner_lines=C.PARTNER_LINES, own=False)
        rec.set_context(ctx, sc, C.WEIGHT, C.WORDS, top=C.TOP)
        real_rerank = rec._context_rerank

        def spy_rerank(cands, tot):
            first = {}
            for i, c in enumerate(cands):
                if c not in first and len(first) < rec.ctx_top:
                    first[c] = i
            rec_log.update(head=list(first), tot=[tot[i] for i in first.values()])
            return real_rerank(cands, tot)

        rec._context_rerank = spy_rerank
        takes = {}

        def read(c_takes, k):
            res = {}
            for name in ["none"] + CONTEXTS:
                ctx.lines.clear()
                rec_log.clear()
                line = "" if name == "none" else ctx_line[name](k)
                if line.strip():
                    ctx.add(C.PARTNER, line)
                t = time.time()
                text = rec.decode_takes(c_takes, use_phrases=False)[0]
                res[name] = {"text": text, "line": line, "sec": time.time() - t, "head": rec_log.get("head"),
                             "tot": rec_log.get("tot"), "lp": rec_log.get("lp")}
            return res

        t0 = time.time()
        for c in ids:
            video = torch.load(os.path.join(CROPS, c + ".pt"))
            rec.decode_takes([(rec.encode_video(video), None)], use_phrases=False)
            takes[c] = rec.takes
            k = key(text_of(c))
            out["one"][c] = {"ref": text_of(c), "person": person, **read(takes[c], k)}
        for a, b in pairs:
            if a in takes and b in takes:
                out["f10"][a] = {"ref": text_of(a), "person": person, **read(takes[a] + takes[b], key(text_of(a)))}
        print(f"{reader} {person}: {len(ids)} clips read ({time.time() - t0:.0f} s)", flush=True)
        rec._context_rerank = real_rerank
        rec = real_rerank = None
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, f"read_{reader}{'_int8' if int8 else ''}.json")
    json.dump(out, open(path, "w"), indent=0)
    print("saved", path)


# -- eval -------------------------------------------------------------------------------
GRID = [(w, c) for w in (0, .1, .2, .3, .5, .7, 1, 1.5, 2, 3) for c in (-2, -1, 0, 1, 2, 3, 5)]


def pick(r, w, c):
    """The guess chosen with weights w, c (the app's arithmetic on the recorded scores)."""
    if not r.get("lp"):
        return r["head"][0] if r.get("head") else r["text"]
    tot = [t + w * l + c * len(g.split()) for t, l, g in zip(r["tot"], r["lp"], r["head"])]
    return r["head"][int(np.argmax(tot))]


def errors(ref, text):
    return edit_distance(norm(ref), norm(text)), len(norm(ref))


def boot(ea, eb, n_words, n=2000):
    rng = np.random.default_rng(0)
    ea, eb, N = map(np.array, (ea, eb, n_words))
    d = []
    for _ in range(n):
        k = rng.integers(0, len(ea), len(ea))
        d.append(100 * (eb[k].sum() - ea[k].sum()) / N[k].sum())
    return np.percentile(d, [2.5, 97.5])


def cmd_eval():
    from lipread import context as C
    for f in sorted(os.listdir(OUT)):
        if not f.startswith("read_"):
            continue
        R = json.load(open(os.path.join(OUT, f)))
        print(f"\n== {f[5:-5]} ==")
        for mode in ("one", "f10"):
            rows = R[mode]
            if not rows:
                continue
            ids = sorted(rows)
            for name in ["none"] + CONTEXTS:
                same = sum(pick(rows[c][name], C.WEIGHT, C.WORDS) == rows[c][name]["text"] for c in ids)
                E = [errors(rows[c]["ref"], rows[c][name]["text"]) for c in ids]
                E0 = [errors(rows[c]["ref"], rows[c]["none"]["text"]) for c in ids]
                wer = lambda P: 100 * sum(e for (e, n), c in zip(E, ids) if rows[c]["person"] in P) / \
                    max(1, sum(n for (e, n), c in zip(E, ids) if rows[c]["person"] in P))
                line = f"  {mode:>3} {name:<10} WER {wer('AB'):5.1f}%  (A {wer('A'):.1f}, B {wer('B'):.1f})"
                if name != "none":
                    lo, hi = boot([e for e, n in E0], [e for e, n in E], [n for e, n in E])
                    better = sum(e < e0 for (e, _), (e0, _) in zip(E, E0))
                    worse = sum(e > e0 for (e, _), (e0, _) in zip(E, E0))
                    secs = np.median([rows[c][name]["sec"] - rows[c]["none"]["sec"] for c in ids])
                    used = np.mean([bool(rows[c][name]["lp"]) for c in ids])
                    line += (f"  vs none [{lo:+.1f}, {hi:+.1f}]  {better} better / {worse} worse  "
                             f"+{secs:.2f} s  line used {used:.0%}")
                if same != len(ids):
                    line += f"  (replay differs on {len(ids) - same})"
                print(line)
            if mode == "one":  # weights fit on the other person, one take
                for name in CONTEXTS:
                    tot_e = tot_n = 0
                    chosen = {}
                    for test in "AB":
                        train = [c for c in ids if rows[c]["person"] != test]
                        best = min(GRID, key=lambda wc: sum(errors(rows[c]["ref"], pick(rows[c][name], *wc))[0]
                                                            for c in train))
                        chosen[test] = best
                        for c in ids:
                            if rows[c]["person"] == test:
                                e, n = errors(rows[c]["ref"], pick(rows[c][name], *best))
                                tot_e, tot_n = tot_e + e, tot_n + n
                    print(f"      {name:<10} weights from the other person: WER {100 * tot_e / tot_n:5.1f}%  w,c {chosen}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["tts", "whisper", "read", "eval"])
    ap.add_argument("reader", nargs="?", default="untuned")
    ap.add_argument("--model", default="base.en")
    ap.add_argument("--int8", action="store_true")
    a = ap.parse_args()
    if a.cmd == "tts":
        cmd_tts()
    elif a.cmd == "whisper":
        cmd_whisper(a.model)
    elif a.cmd == "read":
        cmd_read(a.reader, a.int8)
    else:
        cmd_eval()
