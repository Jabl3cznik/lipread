"""Speed round 3: is each faster variant the same reading? Times, texts and 40-best lists.

  python tools/bench/turbo.py prep [N]            # choose clips, cache their mouth crops
  python tools/bench/turbo.py run <tag>           # read them (env switches pick the variant)
  python tools/bench/turbo.py compare <a> <b>     # same texts / 40-best lists? WER, seconds
  python tools/bench/turbo.py profile             # where the time of one reading goes

Clips: the public webcam recordings (Hugging Face eschmechel/stormhacks-lipread-recordings,
downloaded to data/hf_webcam), every k-th clip in name order so that all sessions are in it
(N clips, default 60), plus F10 pairs: two takes of the same sentence. Mouth crops are made
once with the app's pipeline and cached (data/cache/turbo_crops), so `run` times only what
happens after the crop: the encoder and the sentence search, through the app's Recognizer
(int8, untuned). Saved to data/bench/turbo_<tag>.json.
"""
import glob
import json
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

DS = "data/hf_webcam"
CROPS = "data/cache/turbo_crops"
LIST = "data/bench/turbo_clips.json"


def text_of(c):
    return open(os.path.join(DS, c + ".txt"), encoding="utf-8").read().strip()


def prep(n=60):
    from lipread.recognizer import Recognizer
    ids = sorted(os.path.splitext(os.path.basename(p))[0] for p in glob.glob(os.path.join(DS, "*.mkv")))
    step = max(len(ids) // n, 1)
    one = ids[::step][:n]
    by_text = {}
    for c in ids:
        by_text.setdefault(" ".join(norm(text_of(c))), []).append(c)
    pairs = [v[:2] for v in by_text.values() if len(v) >= 2][:20]
    rec = Recognizer()
    os.makedirs(CROPS, exist_ok=True)
    for c in sorted(set(one) | {c for p in pairs for c in p}):
        p = os.path.join(CROPS, c + ".pt")
        if os.path.exists(p):
            continue
        path, tmp = rec._at_25fps(os.path.join(DS, c + ".mkv"))
        try:
            torch.save(rec.pipe.dataloader.load_data(path, rec.pipe.landmarks_detector(path)), p)
        except Exception as e:  # no face found
            print(f"skip {c}: {e}")
        if tmp:
            os.remove(tmp)
    one = [c for c in one if os.path.exists(os.path.join(CROPS, c + ".pt"))]
    pairs = [p for p in pairs if all(os.path.exists(os.path.join(CROPS, c + ".pt")) for c in p)]
    os.makedirs("data/bench", exist_ok=True)
    json.dump({"one": one, "pairs": pairs}, open(LIST, "w"), indent=1)
    print(f"{len(one)} clips, {len(pairs)} F10 pairs")


def make_rec():
    from lipread.recognizer import Recognizer
    torch.set_num_threads(int(os.environ.get("BENCH_THREADS", 4)))
    return Recognizer()


def run(tag):
    cl = json.load(open(LIST))
    rec = make_rec()
    videos = {c: torch.load(os.path.join(CROPS, c + ".pt")) for c in set(cl["one"]) | {c for p in cl["pairs"] for c in p}}
    c0 = cl["one"][0]
    rec.decode_takes([(rec.encode_video(videos[c0]), None)], use_phrases=False)  # warm-up
    out = {"one": {}, "f10": {}}
    for c in cl["one"]:
        t0 = time.perf_counter()
        enc = rec.encode_video(videos[c])
        te = time.perf_counter()
        text = rec.decode_takes([(enc, None)], use_phrases=False)[0]
        t1 = time.perf_counter()
        nb = rec.takes[0][1]
        out["one"][c] = {"text": text, "nbest": [[t, round(s, 4)] for t, s in nb], "conf": rec.confidence,
                         "seconds": t1 - t0, "encoder": te - t0, "frames": int(videos[c].shape[0]),
                         "steps": getattr(rec.avsr.beam_search, "steps_run", None)}
    for a, b in cl["pairs"]:
        rec.decode_takes([(rec.encode_video(videos[a]), None)], use_phrases=False)
        first = list(rec.takes)
        t0 = time.perf_counter()
        enc = rec.encode_video(videos[b])
        text = rec.decode_takes(first + [(enc, None)], use_phrases=False)[0]
        out["f10"][f"{a}+{b}"] = {"text": text, "seconds": time.perf_counter() - t0, "ref": text_of(a)}
    json.dump(out, open(f"data/bench/turbo_{tag}.json", "w"), indent=1)
    summary(tag, out)


def summary(tag, out):
    e = n = 0
    for c, v in out["one"].items():
        ref = norm(text_of(c))
        e += edit_distance(ref, norm(v["text"]))
        n += len(ref)
    e2 = n2 = 0
    for k, v in out["f10"].items():
        ref = norm(v["ref"])
        e2 += edit_distance(ref, norm(v["text"]))
        n2 += len(ref)
    s1 = [v["seconds"] for v in out["one"].values()]
    se = [v["encoder"] for v in out["one"].values()]
    s2 = [v["seconds"] for v in out["f10"].values()]
    avg = lambda xs: sum(xs) / max(len(xs), 1)
    print(f"{tag}: one take {100 * e / max(n, 1):.1f}% words wrong ({len(s1)} clips), "
          f"F10 {100 * e2 / max(n2, 1):.1f}% ({len(s2)} pairs); seconds one take {avg(s1):.3f} "
          f"(encoder {avg(se):.3f}, search {avg(s1) - avg(se):.3f}), F10 {avg(s2):.3f}")


def compare(a, b):
    A, B = (json.load(open(f"data/bench/turbo_{t}.json")) for t in (a, b))
    same_text = sum(A["one"][c]["text"] == B["one"][c]["text"] for c in A["one"])
    same_nb = sum(A["one"][c]["nbest"] == B["one"][c]["nbest"] for c in A["one"])
    same_nb_text = sum([t for t, _ in A["one"][c]["nbest"]] == [t for t, _ in B["one"][c]["nbest"]] for c in A["one"])
    maxdiff = max(max((abs(x[1] - y[1]) for x, y in zip(A["one"][c]["nbest"], B["one"][c]["nbest"])), default=0)
                  for c in A["one"])
    same_f10 = sum(A["f10"][k]["text"] == B["f10"][k]["text"] for k in A["f10"])
    n = len(A["one"])
    print(f"texts identical {same_text}/{n}; 40-best lists identical {same_nb}/{n} "
          f"(same texts in the same order {same_nb_text}/{n}, largest score difference {maxdiff:.4f}); "
          f"F10 texts identical {same_f10}/{len(A['f10'])}")
    summary(a, A)
    summary(b, B)


def profile():
    """Seconds per stage for the clips (one take): encoder front-end (3D conv + ResNet),
    conformer, and the search split into decoder, language model, CTC and the rest."""
    import collections
    cl = json.load(open(LIST))
    rec = make_rec()
    bs = rec.avsr.beam_search
    timers = collections.defaultdict(float)

    def wrap(obj, name, label):
        f = getattr(obj, name)

        def g(*a, **k):
            t = time.perf_counter()
            r = f(*a, **k)
            timers[label] += time.perf_counter() - t
            return r
        setattr(obj, name, g)

    enc = rec.model.encoder
    wrap(enc.frontend, "forward", "enc.frontend")
    for k, d in bs.full_scorers.items():
        if k == "decoder":
            wrap(d, "forward_one_step", "search.decoder")
        elif k == "lm":
            wrap(d.encoder, "forward_one_step", "search.lm")
    from lipread import fast_search
    wrap(fast_search, "_ctc_score", "search.ctc")
    from espnet.nets.ctc_prefix_score import CTCPrefixScoreTH
    orig = CTCPrefixScoreTH.__call__

    def ctc_call(self, *a, **k):
        t = time.perf_counter()
        r = orig(self, *a, **k)
        timers["search.ctc"] += time.perf_counter() - t
        return r
    CTCPrefixScoreTH.__call__ = ctc_call
    videos = {c: torch.load(os.path.join(CROPS, c + ".pt")) for c in cl["one"]}
    rec.decode_takes([(rec.encode_video(videos[cl["one"][0]]), None)], use_phrases=False)
    timers.clear()
    tot_enc = tot_search = 0.0
    for c in cl["one"]:
        t0 = time.perf_counter()
        e = rec.encode_video(videos[c])
        t1 = time.perf_counter()
        rec.decode_takes([(e, None)], use_phrases=False)
        tot_enc += t1 - t0
        tot_search += time.perf_counter() - t1
    n = len(cl["one"])
    print(f"per clip: encoder {tot_enc / n:.3f} s (front-end {timers['enc.frontend'] / n:.3f}), "
          f"search {tot_search / n:.3f} s")
    for k in sorted(timers):
        if k.startswith("search"):
            print(f"  {k}: {timers[k] / n:.3f} s")
    rest = tot_search - sum(v for k, v in timers.items() if k.startswith("search"))
    print(f"  search.other (selection, top-k, bookkeeping, final rescoring): {rest / n:.3f} s")


def pixels(n=120):
    """Crops from the recorded frames (live_reader) vs from the written clip (the app until
    now): words wrong, and the chunked front-end vs the whole clip at once. Every k-th of all
    clips; face points found per frame as LiveFaces finds them."""
    import tempfile
    import turn_face as T
    from lipread import live_reader as LR
    from lipread import app as APP
    from pipelines.detectors.mediapipe.detector import LandmarksDetector
    import cv2
    rec = make_rec()
    det = LandmarksDetector()
    ids = sorted(os.path.splitext(os.path.basename(p))[0] for p in glob.glob(os.path.join(DS, "*.mkv")))
    ids = ids[::max(len(ids) // n, 1)][:n]
    # PIXEL_NOISE=s: camera noise (Gaussian, std s gray levels, per pixel and frame) added to
    # every frame first: the test videos were compressed, a webcam's raw frames are not
    noise = float(os.environ.get("PIXEL_NOISE", "0"))
    res_path = "data/bench/turbo_pixels.json" if not noise else f"data/bench/turbo_pixels_noise{noise:g}.json"
    res = json.load(open(res_path)) if os.path.exists(res_path) else {}
    for c in ids:
        if c in res:
            continue
        grays = T.read_app_frames(os.path.join(DS, c + ".mkv"))
        if noise:
            import numpy as np
            rng = np.random.default_rng(0)
            grays = [np.clip(g + rng.normal(0, noise, g.shape), 0, 255).astype(np.uint8) for g in grays]
        lms = []
        for g in grays:
            try:
                lms.append(det.detect([cv2.cvtColor(g, cv2.COLOR_GRAY2RGB)], det.full_range_detector)[0])
            except Exception:
                lms.append(None)
        if all(l is None for l in lms):
            continue
        fd, tmp = tempfile.mkstemp(suffix=".mp4")
        os.close(fd)
        APP.write_clip(grays, tmp)
        r = {"ref": text_of(c)}
        try:
            with torch.no_grad():
                enc_a = rec.encode_file(tmp, landmarks=list(lms), yaw=0.0)
                x = LR.to_input(rec, LR.crops_of(rec, grays, lms))
                enc_b = rec.encode_video(x)
                # chunked as live: 8-frame chunks with 2 frames of context
                feats, done, N = [], 0, x.shape[1]
                while done < N:
                    end = min(done + LR.CHUNK, N)
                    a, b = max(done - LR.CONTEXT, 0), min(end + LR.CONTEXT, N)
                    feats.append(LR.front_end(rec, x[:, a:b])[done - a:end - a])
                    done = end
                enc_c = LR.finish_encoder(rec, torch.cat(feats))
            for tag, e in (("clip", enc_a), ("live", enc_b), ("chunked", enc_c)):
                r[tag] = rec.decode_takes([(e, None)], use_phrases=False)[0]
            r["chunk_diff"] = float((enc_b - enc_c).abs().max())
        except Exception as e:
            r["error"] = str(e)
        os.remove(tmp)
        res[c] = r
        json.dump(res, open(res_path, "w"), indent=1)
    tot = {k: [0, 0] for k in ("clip", "live", "chunked")}
    for c, r in res.items():
        if "error" in r:
            continue
        ref = norm(r["ref"])
        for k in tot:
            tot[k][0] += edit_distance(ref, norm(r[k]))
            tot[k][1] += len(ref)
    ok = [r for r in res.values() if "error" not in r]
    print(f"{len(ok)} clips ({len(res) - len(ok)} failed): words wrong, crops from the written clip "
          f"{100 * tot['clip'][0] / tot['clip'][1]:.1f}%, from the recorded frames {100 * tot['live'][0] / tot['live'][1]:.1f}%, "
          f"chunked front-end {100 * tot['chunked'][0] / tot['chunked'][1]:.1f}%")
    print(f"  same text clip/live {sum(r['clip'] == r['live'] for r in ok)}/{len(ok)}, live/chunked "
          f"{sum(r['live'] == r['chunked'] for r in ok)}/{len(ok)}; largest encoder difference live/chunked "
          f"{max(r['chunk_diff'] for r in ok):.2e}")


def motion(x):
    """Mouth movement per frame of a model input (1, t, 88, 88): mean absolute change of
    the lip area from the frame before (0 for the first)."""
    v = x[0] * 0.165 + 0.421
    lips = v[:, 30:80, 14:74]
    m = (lips[1:] - lips[:-1]).abs().mean((1, 2))
    return torch.cat((m[:1] * 0, m))


def trim(pads="4,8,12,1000"):
    """Read each clip only up to where the mouth stops moving (+ pad frames): words wrong
    against the whole clip. End of movement: the last frame whose movement is above
    FRAC of the clip's largest (smoothed over 5 frames)."""
    cl = json.load(open(LIST))
    rec = make_rec()
    pads = [int(p) for p in pads.split(",")]
    fracs = [float(f) for f in os.environ.get("TRIM_FRACS", "0.15,0.25").split(",")]
    tot = {}
    cut = {}
    for c in cl["one"]:
        x = torch.load(os.path.join(CROPS, c + ".pt"))
        m = motion(x)
        ms = torch.nn.functional.avg_pool1d(m[None, None], 5, 1, 2, count_include_pad=False)[0, 0]
        ref = norm(text_of(c))
        for frac in fracs:
            on = torch.nonzero(ms > frac * ms.max()).flatten()
            last = int(on[-1]) if len(on) else x.shape[1] - 1
            for p in pads:
                end = min(last + 1 + p, x.shape[1])
                key = (frac, p)
                text = rec.decode_takes([(rec.encode_video(x[:, :end]), None)], use_phrases=False)[0]
                e = tot.setdefault(key, [0, 0])
                e[0] += edit_distance(ref, norm(text))
                e[1] += len(ref)
                cut.setdefault(key, []).append(x.shape[1] - end)
    for (frac, p), (e, n) in sorted(tot.items()):
        fr = cut[(frac, p)]
        print(f"end at movement > {frac:.2f} of max, + {p:4d} frames: {100 * e / n:.1f}% words wrong, "
              f"frames cut from the end: mean {sum(fr) / len(fr):.1f}")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "prep":
        prep(int(sys.argv[2]) if len(sys.argv) > 2 else 60)
    elif cmd == "run":
        run(sys.argv[2])
    elif cmd == "compare":
        compare(sys.argv[2], sys.argv[3])
    elif cmd == "profile":
        profile()
    elif cmd == "trim":
        trim(*sys.argv[2:3])
    elif cmd == "pixels":
        pixels(int(sys.argv[2]) if len(sys.argv) > 2 else 120)
