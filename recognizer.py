"""Turns a video clip into text. Used by the app, the setup report and tests.

Options (all measured in tests, see README):
  weights   - a personal model made by tools/personalize.py
  fast      - smaller beam search: ~2.7x faster, ~2 points less accurate
  mirror    - also read the mirrored video and average (off by default: on 238
              clips 32.6% -> 32.1%, 13 better / 12 worse - within noise)
  phrases   - a phrasebook: if one of the person's own phrases fits the lips
              about as well as the free guess, type the phrase exactly
"""
import os
import re

import torch

MODEL_CONFIG = os.path.join("configs", "LRS3_V_WER19.1.ini")
LM = ("benchmarks/LRS3/language_models/lm_en_subword/model.pth",
      "benchmarks/LRS3/language_models/lm_en_subword/model.json")
SPM = os.path.join("benchmarks", "spm", "unigram5000.model")
# A phrase is used if its score is at most this much below the free guess.
# Higher = phrases used more often (more help, but more wrong picks).
# Tuned models, fresh test clips, 75% of the person's sentences in the book:
#   person A: margin 6 -> 11.6% WER, 10 -> 10.6%, 15 -> 10.7%
#   person B: margin 6 -> 33.7%, 10 -> 25.7%, 15 -> 28.6% (and worse than no
#   phrasebook at 15 when few of their sentences are in the book)
PHRASE_MARGIN = 10.0


class Recognizer:
    def __init__(self, weights=None, fast=False, mirror=False, phrases=None, device=None,
                 phrase_margin=PHRASE_MARGIN):
        from pipelines.pipeline import InferencePipeline
        from pipelines.model import get_beam_search_decoder
        self.device = device or torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.pipe = InferencePipeline(MODEL_CONFIG, detector="mediapipe", face_track=True, device=self.device)
        self.avsr = self.pipe.model
        self.model = self.avsr.model
        if weights:
            self.model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=False))
            print(f"Using personal model: {weights}")
        self.model.eval()
        if fast:
            self.avsr.beam_search = get_beam_search_decoder(self.model, self.avsr.token_list, LM[0], LM[1],
                                                            0.0, 0.1, 0.3, 10)
            self.avsr.beam_search.to(device=self.device).eval()
            print("Fast mode: smaller search, quicker but slightly less accurate.")
        self.mirror = mirror
        self.phrase_margin = phrase_margin
        self.phrases = []
        if phrases:
            self.load_phrases(phrases)

    # -- phrasebook ------------------------------------------------------
    def load_phrases(self, path):
        import sentencepiece as spm
        if not os.path.exists(SPM):
            raise SystemExit("Phrasebook needs the tokenizer. Run:  python download_models.py")
        sp = spm.SentencePieceProcessor(model_file=SPM)
        idx = {u: i for i, u in enumerate(self.avsr.token_list)}
        self._tok = lambda t: [idx[p] for p in sp.encode(re.sub(r"[^A-Z0-9' ]+", " ", t.upper()).strip(),
                                                          out_type=str) if p in idx]
        lines = [l.strip() for l in open(path, encoding="utf-8") if l.strip() and not l.startswith("#")]
        self.phrases = [(p, self._tok(p)) for p in lines]
        self.phrases = [(p, t) for p, t in self.phrases if t]
        print(f"Phrasebook: {len(self.phrases)} phrases from {path}")

    def _score(self, enc, token_lists, ctc_weight=0.1):
        """How well each token sequence explains the video (log-likelihood, higher = better)."""
        from espnet.nets.pytorch_backend.transformer.mask import target_mask
        sos = eos = self.model.odim - 1
        B, L = len(token_lists), max(len(t) for t in token_lists) + 1
        ys_in = torch.full((B, L), eos, dtype=torch.long, device=enc.device)
        for i, t in enumerate(token_lists):
            ys_in[i, 0] = sos
            ys_in[i, 1:len(t) + 1] = torch.tensor(t)
        pred, _ = self.model.decoder(ys_in, target_mask(ys_in, -1), enc.unsqueeze(0).expand(B, -1, -1), None)
        logp = torch.log_softmax(pred, dim=-1)
        lp = self.model.ctc.log_softmax(enc.unsqueeze(0)).transpose(0, 1)
        T = lp.size(0)
        out = []
        for i, t in enumerate(token_lists):
            tgt = t + [eos]
            att = sum(logp[i, j, tgt[j]].item() for j in range(len(tgt)))
            ctc = -torch.nn.functional.ctc_loss(lp, torch.tensor([t]), torch.tensor([T]), torch.tensor([len(t)]),
                                                blank=0, reduction="sum", zero_infinity=True).item()
            out.append((1 - ctc_weight) * att + ctc_weight * ctc)
        return out

    # -- main entry ------------------------------------------------------
    def encode_file(self, path):
        landmarks = self.pipe.landmarks_detector(path)
        video = self.pipe.dataloader.load_data(path, landmarks)
        return self.encode_video(video)

    def encode_video(self, video):
        with torch.no_grad():
            enc = self.model.encode(video.to(self.device))
            if self.mirror:
                enc = (enc + self.model.encode(torch.flip(video, dims=[-1]).to(self.device))) / 2
        return enc

    def decode(self, enc, use_phrases=True):
        """Returns (text, used_phrase: bool)."""
        with torch.no_grad():
            hyps = self.avsr.beam_search(enc)
            ids = hyps[0].yseq.tolist()
            free = "".join(self.avsr.token_list[i] for i in ids[1:] if self.avsr.token_list[i] != "<eos>")
            free = free.replace("▁", " ").strip()
            if not self.phrases or not use_phrases:
                return free, False
            scores = self._score(enc, [t for _, t in self.phrases])
            best = max(range(len(scores)), key=scores.__getitem__)
            free_score = self._score(enc, [self._tok(free) or [1]])[0]
            if scores[best] >= free_score - self.phrase_margin:
                return self.phrases[best][0], True
            return free, False

    def transcribe(self, path, use_phrases=True):
        return self.decode(self.encode_file(path), use_phrases)

    def __call__(self, path):
        """Free lip reading of a video file, no phrasebook (used by the setup report)."""
        return self.decode(self.encode_file(path), use_phrases=False)[0]
