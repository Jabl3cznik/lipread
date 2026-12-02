"""Turns video clips into text. Used by the app, the setup report and tests.

Options (all measured in tests, see README):
  weights   - a personal model made by tools/personalize.py
  fast      - smaller beam search: ~2.7x faster, ~2 points less accurate
  mirror    - also read the mirrored video and average (no clear gain in tests)
  phrases   - a phrasebook: if one of the person's own phrases fits the lips
              about as well as the free guess, type the phrase exactly
  templates - sentence patterns such as  {call|text} {Anna|Tom} {now|tonight};
              the best-fitting sentence of each pattern is treated like a phrase
              (GRID robot sentences: free reading 101% WER -> patterns 20%)
  contacts  - names (one per line) that get a small bonus inside sentences
  word_list - list mode: always answer with the best item of a list (single
              words, commands, names). With reference clips (the person's setup
              recordings) a 'magnet word' correction is applied.

Several takes: `again(path)` adds another recording of the SAME utterance and
reads all takes together (each take's evidence is added up). Measured: 2 takes
of the same sentence 10.2% -> 7.1% WER, 3 takes 14.0% -> 4.6%; single GRID
letters with the magnet correction 40% -> 47% (2 takes) -> 55% (3 takes).
"""
import hashlib
import json
import os
import re

import torch

import scoring

MODEL_CONFIG = os.path.join("configs", "LRS3_V_WER19.1.ini")
LM = ("benchmarks/LRS3/language_models/lm_en_subword/model.pth",
      "benchmarks/LRS3/language_models/lm_en_subword/model.json")
SPM = os.path.join("benchmarks", "spm", "unigram5000.model")
# A phrase is used if its video score is at most this much (per take) below the
# free guess. Higher = phrases used more often (more help, but more wrong picks).
PHRASE_MARGIN = 10.0
CONTACT_BONUS = 4.0   # tested 2/4/8: 4 balances names found vs names wrongly inserted
MAGNET = 1.0          # strength of the 'magnet word' correction in list mode
CTC_WEIGHT = 0.1
LM_WEIGHT = 0.3
N_ALTERNATIVES = 5


class Recognizer:
    def __init__(self, weights=None, fast=False, mirror=False, phrases=None, device=None,
                 phrase_margin=PHRASE_MARGIN, contacts=None, word_list=None, reference_clips=(),
                 templates=None):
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
                                                            0.0, CTC_WEIGHT, LM_WEIGHT, 10)
            self.avsr.beam_search.to(device=self.device).eval()
            print("Fast mode: smaller search, quicker but slightly less accurate.")
        self.lm = self.avsr.beam_search.full_scorers.get("lm")
        self.eos = self.model.odim - 1
        self.mirror = mirror
        self.phrase_margin = phrase_margin
        self.weights = weights
        self._tok = None
        self.phrases = []
        if phrases:
            self.load_phrases(phrases)
        self.templates = []
        if templates:
            self.load_templates(templates)
        self.contacts = set()
        if contacts:
            self.contacts = {w.lower() for l in self._lines(contacts) for w in re.findall(r"[A-Za-z']+", l)}
            print(f"Contacts: {len(self.contacts)} names from {contacts}")
        self.word_list, self.word_ref = [], None
        if word_list:
            self.load_word_list(word_list, reference_clips)
        self.takes = []           # [(enc, nbest)] of the last utterance, for again()
        self.alternatives = []    # next-best answers for the last utterance

    # -- helpers ---------------------------------------------------------
    @staticmethod
    def _lines(path):
        return [l.strip() for l in open(path, encoding="utf-8") if l.strip() and not l.startswith("#")]

    def tok(self, text):
        if self._tok is None:
            import sentencepiece as spm
            if not os.path.exists(SPM):
                raise SystemExit("This feature needs the tokenizer. Run:  python download_models.py")
            sp = spm.SentencePieceProcessor(model_file=SPM)
            idx = {u: i for i, u in enumerate(self.avsr.token_list)}
            self._tok = lambda t: [idx[p] for p in sp.encode(re.sub(r"[^A-Z0-9' ]+", " ", t.upper()).strip(),
                                                              out_type=str) if p in idx]
        return self._tok(text)

    def _video(self, encs, token_lists):
        return scoring.video_scores(self.model, encs, token_lists, CTC_WEIGHT)

    # -- phrasebook and templates -----------------------------------------
    def load_phrases(self, path):
        self.phrases = [(p, self.tok(p)) for p in self._lines(path)]
        self.phrases = [(p, t) for p, t in self.phrases if t]
        print(f"Phrasebook: {len(self.phrases)} phrases from {path}")

    def load_templates(self, path):
        self.templates = [scoring.parse_template(l) for l in self._lines(path)]
        self.templates = [t for t in self.templates if t]
        print(f"Templates: {len(self.templates)} sentence patterns from {path}")

    # -- list mode -------------------------------------------------------
    def load_word_list(self, path, reference_clips=()):
        self.word_list = [(w, self.tok(w)) for w in self._lines(path)]
        self.word_list = [(w, t) for w, t in self.word_list if t]
        print(f"List mode: {len(self.word_list)} items from {path}")
        refs = sorted(reference_clips)
        if not refs:
            print("  (no reference clips yet - record the setup for the 'magnet word' correction)")
            return
        key = hashlib.sha1(json.dumps([[w for w, _ in self.word_list], refs, str(self.weights)]).encode()).hexdigest()[:12]
        cache = os.path.splitext(path)[0] + f".reference-{key}.json"
        if os.path.exists(cache):
            self.word_ref = json.load(open(cache))
            return
        print(f"  computing the magnet-word correction from {len(refs)} reference clips (once)...")
        sums, n = [0.0] * len(self.word_list), 0
        for clip in refs:
            try:
                enc = self.encode_file(clip)
            except Exception:
                continue
            sums = [a + b for a, b in zip(sums, self._video([enc], [t for _, t in self.word_list]))]
            n += 1
        if n:
            self.word_ref = [x / n for x in sums]
            json.dump(self.word_ref, open(cache, "w"))

    # -- reading ---------------------------------------------------------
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

    def _text(self, hyp):
        ids = hyp.yseq.tolist()
        t = "".join(self.avsr.token_list[i] for i in ids[1:] if self.avsr.token_list[i] != "<eos>")
        return t.replace("▁", " ").strip()

    def _nbest(self, enc):
        with torch.no_grad():
            hyps = self.avsr.beam_search(enc)
        out = []
        for h in hyps[:40]:
            text = self._text(h)
            bonus = CONTACT_BONUS * sum(w in self.contacts for w in re.findall(r"[a-z']+", text.lower())) \
                if self.contacts else 0.0
            out.append((text, float(h.score) + bonus))
        return out

    def _free(self, takes):
        """Best free guess over all takes: (text, video score, alternatives)."""
        if len(takes) == 1:
            ranked = sorted(takes[0][1], key=lambda x: -x[1])
            cands = [t for t, _ in ranked]
            vs = self._video([takes[0][0]], [self.tok(cands[0]) or [1]])[0]
            return cands[0], vs, cands
        cands = list(dict.fromkeys(t for _, nb in takes for t, _ in nb))
        toks = [self.tok(c) or [1] for c in cands]
        vis = self._video([e for e, _ in takes], toks)
        lm = scoring.lm_scores(self.lm, toks, self.eos) if self.lm is not None else [0.0] * len(cands)
        bonus = [CONTACT_BONUS * sum(w in self.contacts for w in re.findall(r"[a-z']+", c.lower()))
                 for c in cands] if self.contacts else [0.0] * len(cands)
        tot = [v + LM_WEIGHT * l + b for v, l, b in zip(vis, lm, bonus)]
        order = sorted(range(len(cands)), key=lambda i: -tot[i])
        return cands[order[0]], vis[order[0]], [cands[i] for i in order]

    def decode_takes(self, takes, use_phrases=True):
        """takes: [(enc, nbest or None)]. Returns (text, used_phrase_or_list_item)."""
        encs = [e for e, _ in takes]
        with torch.no_grad():
            if self.word_list and use_phrases:  # list mode: always one of the items
                toks = [t for _, t in self.word_list]
                sc = self._video(encs, toks)
                if self.word_ref:
                    sc = [s - MAGNET * len(encs) * r for s, r in zip(sc, self.word_ref)]
                order = sorted(range(len(sc)), key=lambda i: -sc[i])
                self.alternatives = [self.word_list[i][0] for i in order[:N_ALTERNATIVES]]
                return self.alternatives[0], True
            takes = [(e, nb if nb is not None else self._nbest(e)) for e, nb in takes]
            self.takes = takes
            free, free_vs, alts = self._free(takes)
            self.alternatives = alts[:N_ALTERNATIVES]
            if not use_phrases or not (self.phrases or self.templates):
                return free, False
            cands = [p for p, _ in self.phrases]
            vs = self._video(encs, [t for _, t in self.phrases]) if self.phrases else []
            for slots in self.templates:
                text, s = scoring.template_decode(self.model, self.tok, encs, slots, ctc_weight=CTC_WEIGHT)
                cands.append(text)
                vs.append(s)
            best = max(range(len(vs)), key=vs.__getitem__)
            if vs[best] >= free_vs - self.phrase_margin * len(encs):
                self.alternatives = [cands[best]] + [a for a in self.alternatives if a != cands[best]][:N_ALTERNATIVES - 1]
                return cands[best], True
            return free, False

    def decode(self, enc, use_phrases=True):
        """One take. Returns (text, used_phrase_or_list_item: bool)."""
        return self.decode_takes([(enc, None)], use_phrases)

    def transcribe(self, path, use_phrases=True):
        """Start a new utterance from one video file."""
        self.takes = []
        enc = self.encode_file(path)
        out = self.decode_takes([(enc, None)], use_phrases)
        if not self.takes:  # list mode does not need n-best lists
            self.takes = [(enc, None)]
        return out

    def again(self, path, use_phrases=True):
        """Another recording of the SAME utterance: read all takes together."""
        enc = self.encode_file(path)
        takes = [(e, nb) for e, nb in self.takes] + [(enc, None)]
        out = self.decode_takes(takes, use_phrases)
        self.takes = takes if self.word_list else self.takes
        return out

    def transcribe_takes(self, paths, use_phrases=True):
        """Several recordings of the same utterance at once."""
        text = self.transcribe(paths[0], use_phrases)
        for p in paths[1:]:
            text = self.again(p, use_phrases)
        return text

    def __call__(self, path):
        """Free lip reading of a video file, no phrasebook (used by the setup report)."""
        return self.transcribe(path, use_phrases=False)[0]
