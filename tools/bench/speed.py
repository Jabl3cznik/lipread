"""Faster reading without losing accuracy? Times and words wrong per decoding variant.

  python tools/bench/speed.py [variants...] [--threads 4]

variants: base, q8 (int8 weights for the decoder and language model), q8all (also the
encoder), beam30, beam20, q8beam30, ...  The mouth crops of the test clips (person A:
data/bench/A_test.ids, 23 sentences x 2 takes; person B: data/bench/B_test.ids) are made
once and shared, so only the reading itself is timed: one take (each clip) and F10
(both takes of a sentence, person A), with the app's Recognizer (untuned model).
"""
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)
os.chdir(ROOT)
import torch  # noqa: E402
from lib import norm, edit_distance  # noqa: E402


def ids(p):
    return [l.strip() for l in open(p) if l.strip()]


def text_of(c):
    return open(f"data/ds/webcam/{c}.txt", encoding="utf-8").read().strip()


def quantize(rec, encoder=False):
    """int8 weights for the Linear layers, in place (every reference to the module sees it)."""
    q = lambda m: torch.ao.quantization.quantize_dynamic(m, {torch.nn.Linear}, dtype=torch.qint8, inplace=True)
    q(rec.model.decoder)
    if rec.lm is not None:
        q(rec.lm)
    if encoder:
        q(rec.model.encoder)


def make(variant):
    from lipread.recognizer import Recognizer, LM, CTC_WEIGHT, LM_WEIGHT
    from pipelines.model import get_beam_search_decoder
    rec = Recognizer(int8=False)
    beam = 40
    if "beam" in variant:
        beam = int(variant.split("beam")[1])
    if beam != 40:
        rec.avsr.beam_search = get_beam_search_decoder(rec.model, rec.avsr.token_list, LM[0], LM[1],
                                                       0.0, CTC_WEIGHT, LM_WEIGHT, beam)
        rec.avsr.beam_search.eval()
        rec.lm = rec.avsr.beam_search.full_scorers.get("lm")
    if variant.startswith("q8"):
        quantize(rec, encoder=variant.startswith("q8all"))
    return rec


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    threads = int(sys.argv[sys.argv.index("--threads") + 1]) if "--threads" in sys.argv else 4
    torch.set_num_threads(threads)
    variants = [a for a in args if not a.isdigit()] or ["base", "q8"]
    A, B = ids("data/bench/A_test.ids"), ids("data/bench/B_test.ids")
    pairs = {}
    for c in A:
        pairs.setdefault(" ".join(norm(text_of(c))), []).append(c)
    pairs = [v[:2] for v in pairs.values() if len(v) >= 2]
    rec0 = make("base")
    videos = {}
    for c in A + B:
        path, tmp = rec0._at_25fps(f"data/ds/webcam/{c}.mkv")
        videos[c] = rec0.pipe.dataloader.load_data(path, rec0.pipe.landmarks_detector(path))
        if tmp:
            os.remove(tmp)
    print(f"{len(videos)} clips cropped", flush=True)
    for v in variants:
        rec = rec0 if v == "base" else make(v)
        e = {"A": [0, 0], "B": [0, 0], "F10": [0, 0]}
        t1, tf = [], []
        for c in A + B:
            t0 = time.time()
            enc = rec.encode_video(videos[c])
            hyp = rec.decode_takes([(enc, None)], use_phrases=False)[0]
            t1.append(time.time() - t0)
            ref = norm(text_of(c))
            k = "A" if c in A else "B"
            e[k][0] += edit_distance(ref, norm(hyp))
            e[k][1] += len(ref)
        for a, b in pairs:
            ta = rec.encode_video(videos[a])
            rec.decode_takes([(ta, None)], use_phrases=False)
            first = rec.takes
            t0 = time.time()
            enc = rec.encode_video(videos[b])
            hyp = rec.decode_takes(first + [(enc, None)], use_phrases=False)[0]
            tf.append(time.time() - t0)
            ref = norm(text_of(a))
            e["F10"][0] += edit_distance(ref, norm(hyp))
            e["F10"][1] += len(ref)
        w = {k: 100 * x / max(n, 1) for k, (x, n) in e.items()}
        print(f"{v:>10}: one take A {w['A']:.1f}% B {w['B']:.1f}%, F10 (A) {w['F10']:.1f}% | "
              f"time one take {sum(t1) / len(t1):.2f} s, F10 {sum(tf) / len(tf):.2f} s", flush=True)


if __name__ == "__main__":
    main()
