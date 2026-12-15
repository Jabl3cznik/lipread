"""Shared helpers for the benchmark tools: models, n-best decoding, scoring, WER."""
import os
import re
import sys

import torch

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "tools"))
from eval_utils import norm as _norm, edit_distance  # noqa: E402
from lipread.scoring import ctc_scores, template_decode  # noqa: E402,F401

# The model writes American spelling; the test sentences use British spelling.
# A spelling difference is not a lip-reading mistake, so both are mapped to one form.
SPELLING = {"neighbours": "neighbors", "neighbour": "neighbor", "theatre": "theater", "colour": "color",
            "favourite": "favorite", "centre": "center", "realise": "realize", "organise": "organize"}


def norm(s):
    return [SPELLING.get(w, w) for w in _norm(s)]

MODEL = ("benchmarks/LRS3/models/LRS3_V_WER19.1/model.pth", "benchmarks/LRS3/models/LRS3_V_WER19.1/model.json")
LM = ("benchmarks/LRS3/language_models/lm_en_subword/model.pth",
      "benchmarks/LRS3/language_models/lm_en_subword/model.json")
SPM = "benchmarks/spm/unigram5000.model"


def wer(pairs):
    """pairs: [(ref, hyp)] -> (errors, words)"""
    e = n = 0
    for r, h in pairs:
        r, h = norm(r), norm(h)
        e += edit_distance(r, h)
        n += len(r)
    return e, n


def active_span(video, pad=8, frac=0.25):
    """(start, end) of the stretch where the mouth moves.
    video: uint8 (T,88,88) mouth crops. Motion = mean absolute change between
    frames in the lip area, smoothed; active = above `frac` of the way from the
    quiet level to the peak. `pad` frames are kept on each side."""
    v = video.float()
    lips = v[:, 30:80, 14:74]
    m = (lips[1:] - lips[:-1]).abs().mean((1, 2))
    if len(m) < 3:
        return 0, len(video)
    m = torch.nn.functional.avg_pool1d(m[None, None], 5, 1, 2, count_include_pad=False)[0, 0]
    lo, hi = torch.quantile(m, 0.2), m.max()
    on = torch.nonzero(m > lo + frac * (hi - lo)).flatten()
    if len(on) == 0:
        return 0, len(video)
    return max(int(on[0]) - pad, 0), min(int(on[-1]) + 2 + pad, len(video))


def video_input(v):
    """uint8 (T,88,88) -> normalized model input (1,T,88,88)."""
    return ((v.float() / 255.0) - 0.421).div(0.165).unsqueeze(0)


class Models:
    def __init__(self, beam=40, ctc=0.1, lm=0.3, weights=None, load_lm=True):
        cwd = os.getcwd()
        os.chdir(HERE)
        try:
            from pipelines.model import AVSR, get_beam_search_decoder
            self.avsr = AVSR("video", MODEL[0], MODEL[1], LM[0] if load_lm else None, LM[1] if load_lm else None,
                             0.0, ctc, lm, beam, "cpu")
            self.model = self.avsr.model
            if weights:
                from lipread import profile_weights
                profile_weights.load_into(self.model, weights)
            self.model.eval()
            self.token_list = self.avsr.token_list
            self.lm = self.avsr.beam_search.full_scorers.get("lm") if load_lm else None
            import sentencepiece as spm
            self.sp = spm.SentencePieceProcessor(model_file=SPM)
        finally:
            os.chdir(cwd)
        self.idx = {u: i for i, u in enumerate(self.token_list)}
        self.eos = self.model.odim - 1

    # -- text <-> tokens -------------------------------------------------
    def tok(self, text):
        t = re.sub(r"[^A-Z0-9' ]+", " ", text.upper()).strip()
        return [self.idx[p] for p in self.sp.encode(t, out_type=str) if p in self.idx]

    def text(self, ids):
        t = "".join(self.token_list[i] for i in ids if i not in (0, self.eos))
        return t.replace("▁", " ").strip()

    # -- beam search -----------------------------------------------------
    def nbest(self, enc, n=40):
        with torch.no_grad():
            hyps = self.avsr.beam_search(enc)
        out = []
        for h in hyps[:n]:
            ids = h.yseq.tolist()[1:]
            d = {"text": self.text(ids), "score": float(h.score), "len": len([i for i in ids if i != self.eos])}
            for k, v in h.scores.items():
                d[k] = float(v)
            out.append(d)
        return out

    def template_decode(self, enc, slots, k=20, ctc=0.1):
        return template_decode(self.model, self.tok, [enc], slots, k, ctc)[0]

    # -- scoring arbitrary token sequences --------------------------------
    @torch.no_grad()
    def score(self, enc, token_lists, parts=("decoder", "ctc", "lm"), batch=256):
        """Per-sequence log-probabilities: {"decoder": [...], "ctc": [...], "lm": [...]}.
        Each sequence is scored as a complete utterance (ending with <eos>)."""
        from espnet.nets.pytorch_backend.transformer.mask import target_mask
        res = {p: [] for p in parts}
        if enc.dim() == 2:
            enc = enc.unsqueeze(0)
        lp_ctc = self.model.ctc.log_softmax(enc).transpose(0, 1) if "ctc" in parts else None  # T,1,V
        for s in range(0, len(token_lists), batch):
            chunk = token_lists[s:s + batch]
            B, L = len(chunk), max(len(t) for t in chunk) + 1
            ys_in = torch.full((B, L), self.eos, dtype=torch.long)
            tgt = torch.full((B, L), -1, dtype=torch.long)
            for i, t in enumerate(chunk):
                ys_in[i, 0] = self.eos  # sos
                ys_in[i, 1:len(t) + 1] = torch.tensor(t, dtype=torch.long)
                tgt[i, :len(t)] = torch.tensor(t, dtype=torch.long)
                tgt[i, len(t)] = self.eos
            mask = tgt >= 0
            g = tgt.clamp(min=0).unsqueeze(-1)
            if "decoder" in parts:
                pred, _ = self.model.decoder(ys_in, target_mask(ys_in, -1), enc.expand(B, -1, -1), None)
                lp = torch.log_softmax(pred, -1).gather(-1, g).squeeze(-1)
                res["decoder"] += (lp * mask).sum(1).tolist()
            if "lm" in parts and self.lm is not None:
                x = ys_in.clone()
                for i, t in enumerate(chunk):
                    x[i, len(t) + 1:] = 0  # padding id for the LM mask
                h, _ = self.lm.encoder(self.lm.embed(x), self.lm._target_mask(x))
                lp = torch.log_softmax(self.lm.decoder(h), -1).gather(-1, g).squeeze(-1)
                res["lm"] += (lp * mask).sum(1).tolist()
            if "ctc" in parts:
                T = lp_ctc.size(0)
                lens = torch.tensor([max(len(t), 1) for t in chunk])
                tg = torch.cat([torch.tensor(t if t else [1], dtype=torch.long) for t in chunk])
                l = torch.nn.functional.ctc_loss(lp_ctc.expand(-1, B, -1), tg, torch.full((B,), T), lens,
                                                 blank=0, reduction="none", zero_infinity=True)
                res["ctc"] += (-l).tolist()
        return res
