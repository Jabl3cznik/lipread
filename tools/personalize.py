"""Tune the lip-reading model to one person (CPU friendly).

Only the last encoder blocks and the decoder are trained; the earlier layers are
frozen and their output is computed once and cached, so this runs without a GPU.

Usage:
  python tools/personalize.py prepare  <manifest.tsv> <cache_dir>
  python tools/personalize.py train    <cache_dir> <train_ids.txt> <val_ids.txt> <out.pth>
  python tools/personalize.py evaluate <cache_dir> <ids.txt> [--weights out.pth]
  python tools/personalize.py shrink   <model.pth>...   (older full-size files -> tuned part only)
  python tools/personalize.py daily    <user>           (setup + clips kept from daily use -> the profile's model)

manifest.tsv: <id>\t<video path>\t<sentence>   (one line per clip, video at any fps)
"""
import argparse
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time

import torch

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
os.chdir(HERE)
torch.set_num_threads(os.cpu_count() or 4)

from lipread import profile_weights as PW  # noqa: E402

CONFIG = "configs/LRS3_V_WER19.1.ini"
N_TRAINABLE_BLOCKS = 3  # last encoder blocks that are tuned


def load_pipeline():
    from pipelines.pipeline import InferencePipeline
    return InferencePipeline(CONFIG, detector="mediapipe", face_track=True, device=torch.device("cpu"))


def tokenizer(spm_path):
    import sentencepiece as spm
    sp = spm.SentencePieceProcessor(model_file=spm_path)
    units = ["<blank>"] + [l.split()[0] for l in open("pipelines/tokens/unigram5000_units.txt").read().splitlines()] + ["<eos>"]
    idx = {u: i for i, u in enumerate(units)}

    def encode(text):
        text = re.sub(r"[^A-Z0-9' ]+", " ", text.upper()).strip()
        return [idx[p] for p in sp.encode(text, out_type=str) if p in idx]
    return encode


def split_encoder(model):
    enc = model.encoder
    blocks = list(enc.encoders)
    k = len(blocks) - N_TRAINABLE_BLOCKS
    return enc, blocks[:k], blocks[k:]


def frozen_features(model, video):
    """frontend + embedding + frozen blocks -> cacheable features"""
    enc, frozen, _ = split_encoder(model)
    with torch.no_grad():
        x = enc.frontend(video.unsqueeze(0))
        x = enc.embed(x)
        masks = None
        for b in frozen:
            x, masks = b(x, masks)
    # The positional encoding is a view into a large precomputed table (~30 MB).
    # Saving or keeping the view keeps the whole table for every clip (41 GB of
    # cache for 1,380 short clips, and out-of-memory during tuning), so copy it.
    if isinstance(x, tuple):
        return tuple(t.clone() for t in x)
    return x.clone()  # tensor or (tensor, pos_emb)


def trainable_forward(model, feats):
    enc, _, trainable = split_encoder(model)
    x, masks = feats, None
    for b in trainable:
        x, masks = b(x, masks)
    if isinstance(x, tuple):
        x = x[0]
    if enc.normalize_before:
        x = enc.after_norm(x)
    return x


def augment(feats, max_frac=0.1, n_masks=2):
    """Blank out a few short stretches of time so the model cannot memorise clips."""
    x = feats[0] if isinstance(feats, tuple) else feats
    x = x.clone()
    T = x.size(1)
    for _ in range(n_masks):
        w = random.randint(0, max(1, int(T * max_frac)))
        s = random.randint(0, max(0, T - w))
        x[:, s:s + w] = x.mean()
    return (x,) + tuple(feats[1:]) if isinstance(feats, tuple) else x


def video_variant(video, rng):
    """A realistic variation of a mouth-crop video (1, T, H, W), normalised values:
    speaking speed +-10%, mirror, small camera shift, brightness/contrast."""
    import torch.nn.functional as F
    v = video
    if rng.random() < 0.5:  # speaking speed
        s = rng.choice([0.9, 1.1])
        T = v.shape[1]
        idx = torch.linspace(0, T - 1, max(2, round(T / s))).round().long()
        v = v[:, idx]
    if rng.random() < 0.5:  # mirror
        v = torch.flip(v, dims=[-1])
    dx, dy = rng.randint(-4, 4), rng.randint(-4, 4)  # camera shift
    if dx or dy:
        H, W = v.shape[-2:]
        p = F.pad(v, (4, 4, 4, 4), mode="replicate")
        v = p[..., 4 + dy:4 + dy + H, 4 + dx:4 + dx + W]
    a, b = rng.uniform(0.85, 1.15), rng.uniform(-0.2, 0.2)  # contrast, brightness
    return (v * a + b).contiguous()


# ----------------------------------------------------------------------------
def cmd_prepare(a):
    pipe = load_pipeline()
    model = pipe.model.model
    os.makedirs(a.cache_dir, exist_ok=True)
    rows = [l.rstrip("\n").split("\t") for l in open(a.manifest, encoding="utf-8") if l.strip()]
    have_ffmpeg = shutil.which("ffmpeg") is not None
    if not have_ffmpeg:
        print("ffmpeg not found: using videos as they are (fine for clips from lipread --record, "
              "which are already 25 fps)")
    with tempfile.TemporaryDirectory() as td:
        for cid, path, text in rows:
            out = os.path.join(a.cache_dir, cid + ".pt")
            if os.path.exists(out):
                continue
            tmp = os.path.join(td, "c.mp4")
            if have_ffmpeg:
                subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", path, "-an", "-vf", "fps=25",
                                "-c:v", "libx264", "-crf", "18", tmp], check=True)
            else:
                tmp = path
            front = None
            try:
                if not getattr(a, "no_turn_back", False):
                    # a face seen from the side is turned back to the front, as when reading
                    # (recognizer.to_front), so the model is tuned on the faces it will read
                    from lipread.recognizer import to_front
                    tmp, front, yaw = to_front(tmp)
                    if front:
                        print(f"  {cid}: face turned {yaw:.0f} deg, turned back to the front")
                lm = pipe.landmarks_detector(tmp)
                video = pipe.dataloader.load_data(tmp, lm)
            except Exception as e:
                print(f"skip {cid}: {e}")
                continue
            finally:
                if front:
                    os.remove(front)
            feats = frozen_features(model, video)
            torch.save({"text": text, "video": video, "feats": feats, "blocks": N_TRAINABLE_BLOCKS}, out)
            print(f"prepared {cid} ({video.shape[1]} frames)", flush=True)


def loss_fn(model, feats, ys, ctc_weight):
    from espnet.nets.pytorch_backend.transformer.add_sos_eos import add_sos_eos
    from espnet.nets.pytorch_backend.transformer.mask import target_mask
    hs = trainable_forward(model, feats)
    hlens = torch.tensor([hs.size(1)])
    ys = torch.tensor([ys])
    loss_ctc = model.ctc(hs, hlens, ys)
    ys_in, ys_out = add_sos_eos(ys, model.sos, model.eos, model.ignore_id)
    pred, _ = model.decoder(ys_in, target_mask(ys_in, model.ignore_id), hs, None)
    loss_att = model.criterion(pred, ys_out)
    return ctc_weight * loss_ctc + (1 - ctc_weight) * loss_att


def load_items(cache_dir, ids_file, encode, model=None):
    items = []
    for cid in open(ids_file).read().split():
        p = os.path.join(cache_dir, cid + ".pt")
        if os.path.exists(p):
            d = torch.load(p, weights_only=True)
            feats = d["feats"]
            if d.get("blocks", 3) != N_TRAINABLE_BLOCKS:  # cached at another cut point
                model.eval()
                feats = frozen_features(model, d["video"])
            items.append((cid, feats, encode(d["text"]), d["text"], d["video"]))
    return items


class LoRALinear(torch.nn.Module):
    """A frozen Linear layer plus a small trainable low-rank change (B @ A)."""

    def __init__(self, base, r, alpha):
        super().__init__()
        self.base = base
        self.A = torch.nn.Parameter(torch.empty(r, base.in_features))
        torch.nn.init.kaiming_uniform_(self.A, a=5 ** 0.5)
        self.B = torch.nn.Parameter(torch.zeros(base.out_features, r))
        self.scale = alpha / r

    def forward(self, x):
        return self.base(x) + (x @ self.A.t() @ self.B.t()) * self.scale


def add_lora(model, modules, r):
    """Wrap every Linear layer inside `modules`; returns {key prefix: wrapper}."""
    inside = {id(m) for top in modules for m in top.modules()}
    wrapped = {}
    for name, parent in list(model.named_modules()):
        if id(parent) not in inside:
            continue
        for child_name, child in list(parent.named_children()):
            if isinstance(child, torch.nn.Linear):
                w = LoRALinear(child, r, 2 * r)
                setattr(parent, child_name, w)
                wrapped[f"{name}.{child_name}" if name else child_name] = w
    return wrapped


def merged_state(model, wrapped):
    """The model's state dict with each low-rank change folded into its Linear weight."""
    sd = model.state_dict()
    if not wrapped:
        return sd
    out = {k: v for k, v in sd.items() if not any(k.startswith(p + ".") for p in wrapped)}
    with torch.no_grad():
        for p, w in wrapped.items():
            out[p + ".weight"] = w.base.weight + w.scale * (w.B @ w.A)
            if w.base.bias is not None:
                out[p + ".bias"] = w.base.bias.detach().clone()
    return out


def cmd_train(a):
    global N_TRAINABLE_BLOCKS
    N_TRAINABLE_BLOCKS = a.blocks
    random.seed(a.seed)
    torch.manual_seed(a.seed)
    pipe = load_pipeline()
    model = pipe.model.model
    encode = tokenizer(a.spm)
    train = load_items(a.cache_dir, a.train_ids, encode, model)
    val = load_items(a.cache_dir, a.val_ids, encode, model)
    print(f"train clips: {len(train)}  val clips: {len(val)}")
    if a.copies > 0:  # extra, varied versions of each training clip
        rng = random.Random(0)
        model.eval()
        extra = []
        for cid, _, y, text, video in train:
            for k in range(a.copies):
                extra.append((f"{cid}_v{k}", frozen_features(model, video_variant(video, rng)), y, text, None))
        train += extra
        print(f"added {len(extra)} varied copies -> {len(train)} training examples", flush=True)

    blend = getattr(a, "blend", None)
    blend = 1.0 if blend is None else blend
    # the downloaded weights: model files hold only what tuning changes (profile_weights.py)
    original = {k: v.detach().clone() for k, v in model.state_dict().items()}
    for p in model.parameters():
        p.requires_grad = False
    enc, _, trainable = split_encoder(model)
    wrapped = {}
    if getattr(a, "lora", 0):  # low-rank changes only (few numbers to learn: less over-fitting?)
        wrapped = add_lora(model, trainable + ([] if getattr(a, "encoder_only", False) else [model.decoder]), a.lora)
        params = [p for w in wrapped.values() for p in (w.A, w.B)]
        a.average = 1
    else:
        params = [p for b in trainable for p in b.parameters()]
        if not getattr(a, "encoder_only", False):  # encoder-only: learn how this person's lips look,
            params += list(model.decoder.parameters()) + list(model.ctc.parameters())  # not what they say
        if enc.normalize_before:
            params += list(enc.after_norm.parameters())
    for p in params:
        p.requires_grad = True
    print(f"trainable parameters: {sum(p.numel() for p in params)/1e6:.1f}M")
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.01)

    def evaluate_loss():
        model.eval()
        with torch.no_grad():
            return sum(loss_fn(model, f, y, a.ctc_weight).item() for _, f, y, _, _ in val) / max(len(val), 1)

    best = evaluate_loss()
    print(f"epoch 0  val loss {best:.3f}")
    PW.save(merged_state(model, wrapped), a.out, original)
    bad = 0
    kept = []
    for ep in range(1, a.epochs + 1):
        model.train()
        random.shuffle(train)
        t, tot = time.time(), 0.0
        for _, f, y, _, _ in train:
            loss = loss_fn(model, augment(f) if a.augment else f, y, a.ctc_weight)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 5.0)
            opt.step()
            tot += loss.item()
        v = evaluate_loss()
        print(f"epoch {ep}  train loss {tot/len(train):.3f}  val loss {v:.3f}  ({time.time()-t:.0f}s)", flush=True)
        if a.average > 1:  # remember the best few rounds (trainable weights only)
            names = {n for n, p in model.named_parameters() if p.requires_grad}
            kept.append((v, {k: t_.detach().clone() for k, t_ in model.state_dict().items() if k in names}))
            kept.sort(key=lambda x: x[0])
            del kept[a.average:]
        if v < best:
            best, bad = v, 0
            PW.save(merged_state(model, wrapped), a.out, original)
        else:
            bad += 1
            if bad >= a.patience:
                break
    print(f"best val loss {best:.3f}, saved {a.out}")
    if a.average > 1 and len(kept) > 1:
        state = model.state_dict()
        for k in kept[0][1]:
            state[k] = sum(s[k] for _, s in kept) / len(kept)
        model.load_state_dict(state)
        v = evaluate_loss()
        print(f"average of best {len(kept)} rounds: val loss {v:.3f}")
        if v < best:
            PW.save(merged_state(model, wrapped), a.out, original)
            print(f"saved averaged model to {a.out}")
    if blend < 1:
        # blend with the original: keeps the general skill (one take of a new sentence) and most
        # of the personal gain; in tests (3 runs averaged, through the app) two takes went
        # 5.5% -> 4.7% words wrong and list words 65% -> 69%, one take 10.2% -> 12.6% (docs/benchmarks.md)
        tuned = torch.load(a.out, map_location="cpu", weights_only=True)
        full = os.path.splitext(a.out)[0] + "_full.pth"
        torch.save(tuned, full)
        torch.save(blended(tuned, original, blend), a.out)
        print(f"saved {a.out}: {blend:.0%} tuned + {1 - blend:.0%} original (unblended copy: {full})")


def blended(part, original, blend):
    """(1 - blend) * original + blend * tuned, for the tensors tuning changed."""
    return {k: ((1 - blend) * original[k] + blend * v) if v.is_floating_point() else v for k, v in part.items()}


def cmd_daily(a):
    """Setup recordings + the clips kept from daily use (daily.py) -> the profile's model.

    Tuned as the setup is (visual part only, 3 runs averaged, 70/30 blend): in tests that
    is what gained (person A: one take 12.2% -> 10.2% words wrong with 39 daily clips)."""
    from lipread import daily
    from lipread import enrollment
    prof = enrollment.profile_dir(a.user)
    rows = []
    setup = os.path.join(prof, "manifest.tsv")
    if os.path.exists(setup):
        rows += [l.rstrip("\n").split("\t")[:3] for l in open(setup, encoding="utf-8") if l.strip()]
    kept = daily.rows(a.user)
    rows += [(f"{a.user}_daily_{cid}", path, text) for cid, path, text, _ in kept if os.path.exists(path)]
    print(f"{len(rows) - len(kept)} setup clips + {len(kept)} clips from daily use")
    if len(kept) < 10:
        sys.exit("Fewer than 10 clips kept from daily use yet - dictate a while longer first.")
    a.manifest = os.path.join(prof, "daily_manifest.tsv")
    with open(a.manifest, "w", encoding="utf-8") as f:
        for r in rows:
            f.write("\t".join(r) + "\n")
    a.out = os.path.join(prof, "model.pth")
    a.encoder_only = True  # as tested; tuning the whole model on many sentences was not tried with these
    cmd_auto(a)
    daily.mark_tuned(a.user)


def cmd_shrink(a):
    """Older profiles saved the whole 1 GB model; keep only the tuned part (same readings)."""
    original = load_pipeline().model.model.state_dict()
    for f in a.files:
        before = os.path.getsize(f)
        part = PW.changed(torch.load(f, map_location="cpu", weights_only=True), original)
        torch.save(part, f + ".tmp")
        os.replace(f + ".tmp", f)
        print(f"{f}: {before / 1e6:.0f} MB -> {os.path.getsize(f) / 1e6:.0f} MB ({len(part)} tuned tensors)")


def cmd_evaluate(a):
    sys.path.insert(0, os.path.join(HERE, "tools"))
    pipe = load_pipeline()
    if a.weights:
        PW.load_into(pipe.model.model, a.weights)
    pipe.model.model.eval()
    from eval_utils import wer_counts
    tot_e = tot_w = 0
    for cid in open(a.ids).read().split():
        p = os.path.join(a.cache_dir, cid + ".pt")
        if not os.path.exists(p):
            continue
        d = torch.load(p, weights_only=True)
        hyp = pipe.model.infer(d["video"])
        e, w = wer_counts(d["text"], hyp)
        tot_e += e; tot_w += w
        print(f"[{e}/{w}] REF: {d['text']} | HYP: {hyp}", flush=True)
    print(f"WER: {tot_e/max(tot_w,1):.1%} ({tot_e}/{tot_w})")


def cmd_auto(a):
    """prepare + split + train in one step (what most people want)."""
    a.manifest = os.path.abspath(a.manifest)
    a.out = os.path.abspath(a.out)
    a.cache_dir = os.path.join(os.path.dirname(a.out), "cache")
    cmd_prepare(a)
    ids = [l.split("\t")[0] for l in open(a.manifest, encoding="utf-8") if l.strip()]
    ids = [i for i in ids if os.path.exists(os.path.join(a.cache_dir, i + ".pt"))]
    # check set: about 15% of the sentence clips (word clips are too short to judge by);
    # a word-list recording (tools/word_prompts.py) has no sentences, so then 15% of all clips
    texts = {l.split("\t")[0]: l.rstrip("\n").split("\t")[2] for l in open(a.manifest, encoding="utf-8") if l.strip()}
    sentences = [i for i in ids if len(texts[i].split()) >= 3]
    pool = sentences if len(sentences) >= 20 else ids[:]
    # Setup recordings (a word and a sentence per sound) mix many single words with the
    # sentences. Tuning the whole model on that mix never improved on the check sentences
    # in tests (it kept the untuned model); tuning only the visual encoder did: single
    # words 65% -> 75% right (docs/benchmarks.md, "The personal sound library").
    if getattr(a, "blend", None) is None:  # setup / sentence recordings: blend; word lists: keep full strength
        a.blend = 0.7 if len(sentences) >= 20 else 1.0
    words_share = 1 - len(sentences) / max(len(ids), 1)
    if words_share >= 0.25 and len(sentences) >= 20 and not getattr(a, "encoder_only", False):
        a.encoder_only = True
        print(f"{100 * words_share:.0f}% of the clips are single words: tuning only the visual encoder")
    random.Random(0).shuffle(pool)
    val = pool[:max(3, len(pool) * 15 // 100)]
    train = [i for i in ids if i not in val]
    if len(train) < 20:
        sys.exit(f"Only {len(train)} usable clips - record more before tuning.")
    folder = os.path.dirname(a.out)
    a.train_ids, a.val_ids = os.path.join(folder, "train_ids.txt"), os.path.join(folder, "val_ids.txt")
    open(a.train_ids, "w").write("\n".join(train) + "\n")
    open(a.val_ids, "w").write("\n".join(val) + "\n")
    runs = max(1, getattr(a, "runs", 1))
    if runs == 1:
        cmd_train(a)
    else:
        average_runs(a, runs)
    print(f"\nDone. The app will use {a.out} automatically for this user.")


def average_runs(a, runs):
    """Train `runs` times (seeds 0..runs-1) and average the weights. With ~90 setup clips one
    run is a lottery: three seeds gave 10.2% / 10.6% / 12.2% (another split: 10.2% / 11.0%
    / 13.4%) words wrong on the same test; the average of the three weights reads like a
    typical run (10.2%), so nobody gets the unlucky one (docs/benchmarks.md, "The personal sound library")."""
    blend, out = a.blend, a.out
    stem = os.path.splitext(out)[0]
    parts = []
    for k in range(runs):
        print(f"\n--- tuning run {k + 1} of {runs} (seed {k}) ---", flush=True)
        a.seed, a.blend, a.out = k, 1.0, f"{stem}_run{k}.pth"
        cmd_train(a)
        parts.append(a.out)
    a.blend, a.out = blend, out
    original = load_pipeline().model.model.state_dict()
    sds = [PW.full(torch.load(p, map_location="cpu", weights_only=True), original) for p in parts]
    avg = {k: (sum(s[k] for s in sds) / len(sds)) if sds[0][k].is_floating_point() else sds[0][k] for k in sds[0]}
    for p in parts:
        os.remove(p)
    if blend is None or blend >= 1:
        PW.save(avg, out, original)
        print(f"saved {out}: average of {runs} runs")
        return
    PW.save(avg, stem + "_full.pth", original)
    torch.save(blended(PW.changed(avg, original), original, blend), out)
    print(f"saved {out}: average of {runs} runs, {blend:.0%} tuned + {1 - blend:.0%} original "
          f"(unblended copy: {stem}_full.pth)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare"); p.add_argument("manifest"); p.add_argument("cache_dir")
    p.add_argument("--no-turn-back", action="store_true", help="do not turn faces seen from the side back to the front")
    tr = sub.add_parser("train"); tr.add_argument("cache_dir"); tr.add_argument("train_ids"); tr.add_argument("val_ids"); tr.add_argument("out")
    au = sub.add_parser("auto", help="prepare, split and train from one manifest")
    au.add_argument("manifest"); au.add_argument("out")
    au.add_argument("--no-turn-back", action="store_true", help="do not turn faces seen from the side back to the front")
    au.add_argument("--runs", type=int, default=3, help="train this many times (different seeds) and average the weights: steadier results, takes longer")
    dl = sub.add_parser("daily", help="tune again on the setup plus the clips the app kept from daily use")
    dl.add_argument("user")
    dl.add_argument("--no-turn-back", action="store_true", help="do not turn faces seen from the side back to the front")
    dl.add_argument("--runs", type=int, default=3, help="train this many times (different seeds) and average the weights")
    for p in (tr, au, dl):
        p.add_argument("--epochs", type=int, default=15); p.add_argument("--lr", type=float, default=5e-5)
        p.add_argument("--ctc-weight", type=float, default=0.1); p.add_argument("--patience", type=int, default=3)
        p.add_argument("--spm", default="benchmarks/spm/unigram5000.model", help="tokenizer (downloaded by python -m lipread.download)")
        p.add_argument("--blocks", type=int, default=3, help="how many of the last encoder blocks to tune")
        p.add_argument("--seed", type=int, default=0, help="random seed (training order)")
        p.add_argument("--blend", type=float, default=None,
                       help="share of the tuned model mixed with the original (auto: 0.7 with sentences, "
                            "1.0 for word lists; train: 1.0)")
        p.add_argument("--encoder-only", action="store_true",
                       help="tune only the visual encoder, keep the decoder (sentence knowledge) as it is")
        p.add_argument("--copies", type=int, default=0,
                       help="add N varied copies of each training clip (speed, mirror, shift, brightness); "
                            "not recommended: made fresh-sentence results worse in tests")
        p.add_argument("--average", type=int, default=1, help="average the best K training rounds")
        p.add_argument("--lora", type=int, default=0,
                       help="learn only low-rank changes of this rank (e.g. 8) instead of the full layers (experiment)")
        p.add_argument("--augment", action="store_true", help="randomly blank short stretches during training (not recommended: made results worse in tests)")
    p = sub.add_parser("evaluate"); p.add_argument("cache_dir"); p.add_argument("ids"); p.add_argument("--weights")
    p = sub.add_parser("shrink", help="rewrite older full-size model files to hold only what tuning changed")
    p.add_argument("files", nargs="+")
    a = ap.parse_args()
    {"prepare": cmd_prepare, "train": cmd_train, "auto": cmd_auto, "evaluate": cmd_evaluate,
     "shrink": cmd_shrink, "daily": cmd_daily}[a.cmd](a)


if __name__ == "__main__":
    main()
