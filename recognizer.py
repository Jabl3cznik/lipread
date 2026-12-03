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
import math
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
# Phrasebook decision with reference clips (rule "R1", tests in tools/bench/phrasebook.py):
# pick the phrase with the best magnet-corrected score, use it if its video score
# + PHRASE_BONUS (per take) beats the free guess's video score + LM_WEIGHT * its
# language-model score. All 238 webcam clips, untuned model, 100% / 75% / 50% of
# the sentences in the phrasebook: old rule 13.7% / 19.5% / 24.1% WER,
# this rule 3.7% / 11.5% / 17.5% (phrases typed exactly right: 100% / 94% / 86%).
PHRASE_BONUS = 6.0
PHRASE_MAGNET = 1.0
CTC_WEIGHT = 0.1
LM_WEIGHT = 0.3
N_ALTERNATIVES = 5
# Turn the face back to the front only when it is turned at least this far to the side
# (yaw as MediaPipe measures it, relative to the average straight-on face). In simulated
# side views (tools/bench/angle_sweep.py, front_gate.py) turning back cut words wrong from
# 56% to 35% with the camera 45 deg to the side (measured yaw 27-33), did not help at
# 30 deg (measured 14-22) and hurt when only the height was off (camera 20 deg above:
# 30% -> 37%), so the height is never corrected and smaller turns are left alone.
FRONT_MIN_YAW = 25.0
# How sure a one-take free reading is: the share of the 40 best guesses' probability
# (softmax of their scores) that falls on guesses with the same words as the answer.
# Below UNSURE the app suggests a second take (F10). Chosen on 169 webcam clips (90% of
# the readings below it were wrong) and checked on 69 others (persons A and B, untuned:
# 26-30% of the readings flagged, 75-86% of those wrong; the unflagged ones had 4% / 13%
# words wrong against 26% / 41% for the flagged).
UNSURE = 0.5


class Recognizer:
    def __init__(self, weights=None, fast=False, mirror=False, phrases=None, device=None,
                 phrase_margin=PHRASE_MARGIN, contacts=None, word_list=None, reference_clips=(),
                 templates=None, frontalize=False, int8=True):
        self.reference_clips = sorted(reference_clips)
        self.frontalize = frontalize
        self.last_yaw = 0.0  # how far (degrees) the face in the last file was turned to the side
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
        if int8 and self.device.type == "cpu":
            # 8-bit weights for the encoder, decoder and language model (Linear layers): on 69
            # test clips one take 4.3 s -> 2.7 s and F10 5.7 s -> 3.5 s on 4 CPU cores, words
            # wrong unchanged (A 11.0% -> 11.0%, B 28.2% -> 25.8%, F10 5.5% -> 4.7%;
            # tools/bench/speed.py). In place, so every holder of these modules uses them.
            q = lambda m: torch.ao.quantization.quantize_dynamic(m, {torch.nn.Linear}, dtype=torch.qint8,
                                                                 inplace=True)
            for m in (self.model.encoder, self.model.decoder, self.lm):
                if m is not None:
                    q(m)
        self.eos = self.model.odim - 1
        self.mirror = mirror
        self.phrase_margin = phrase_margin
        self.weights = weights
        self._tok = None
        self.phrases, self.phrase_ref = [], None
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
        self.confidence = None    # how sure the last one-take free reading was (0-1), see UNSURE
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
        self.phrase_path = path

    def _phrase_reference(self):
        if self.phrase_ref is None and self.phrases and self.reference_clips:
            self.phrase_ref = self._reference(self.phrase_path, self.phrases, self.reference_clips) or []
        return self.phrase_ref or None

    def load_templates(self, path):
        self.templates = [scoring.parse_template(l) for l in self._lines(path)]
        self.templates = [t for t in self.templates if t]
        print(f"Templates: {len(self.templates)} sentence patterns from {path}")

    # -- 'magnet' reference ---------------------------------------------------
    def _reference(self, path, items, refs):
        """Average video score of each item (text, tokens) over the person's reference
        clips. Some items fit almost any mouth movement; subtracting this average
        stops them from winning too often. Cached next to `path`."""
        refs = sorted(refs)
        if not refs:
            return None
        key = hashlib.sha1(json.dumps([[w for w, _ in items], refs, str(self.weights)]).encode()).hexdigest()[:12]
        cache = os.path.splitext(path)[0] + f".reference-{key}.json"
        if os.path.exists(cache):
            return json.load(open(cache))
        print(f"  computing the 'magnet' correction from {len(refs)} reference clips (once)...")
        sums, n = [0.0] * len(items), 0
        for clip in refs:
            try:
                enc = self.encode_file(clip)
            except Exception:
                continue
            sums = [a + b for a, b in zip(sums, self._video([enc], [t for _, t in items]))]
            n += 1
        if not n:
            return None
        ref = [x / n for x in sums]
        json.dump(ref, open(cache, "w"))
        return ref

    # -- list mode -------------------------------------------------------
    def load_word_list(self, path, reference_clips=()):
        self.word_list = [(w, self.tok(w)) for w in self._lines(path)]
        self.word_list = [(w, t) for w, t in self.word_list if t]
        print(f"List mode: {len(self.word_list)} items from {path}")
        self.word_ref = self._reference(path, self.word_list, reference_clips)
        if self.word_ref is None:
            print("  (no reference clips yet - record the setup for the 'magnet word' correction)")

    # -- reading ---------------------------------------------------------
    def encode_file(self, path, landmarks=None):
        """landmarks: the face points of every frame of `path`, if the app already found
        them while recording (LiveFaces); found here otherwise."""
        path, tmp = self._at_25fps(path)
        tmp2 = None
        try:
            if self.frontalize:
                path, tmp2 = self._to_front(path)
            if tmp or tmp2 or landmarks is None:  # other frames than the ones recorded
                landmarks = self.pipe.landmarks_detector(path)
            video = self.pipe.dataloader.load_data(path, landmarks)
        finally:
            for t in (tmp, tmp2):
                if t:
                    os.remove(t)
        return self.encode_video(video)

    def _to_front(self, path):
        """Someone facing the camera from the side (camera beside the screen): turn the
        face in the video back to the front (face_turn.py) when it is turned at least
        FRONT_MIN_YAW. Returns (path to read, temporary file or None)."""
        import cv2
        import numpy as np
        import face_turn
        cap = cv2.VideoCapture(path)
        frames = []
        while True:
            ok, img = cap.read()
            if not ok:
                break
            frames.append(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img)
        cap.release()
        # quick look first (every 5th frame, ~0.3 s): most faces are not turned
        lms = [l for l in face_turn.landmarks(frames[::5]) if l is not None]
        if not lms:  # no face found: leave it to the normal face tracker
            return path, None
        ref = face_turn.front_reference()
        self.last_yaw = float(face_turn.head_angles(np.median(lms, 0))[0] - face_turn.head_angles(ref)[0])
        if abs(self.last_yaw) < FRONT_MIN_YAW:
            return path, None
        try:
            t = face_turn.Turner(frames)
        except ValueError:
            return path, None
        import tempfile
        fd, tmp = tempfile.mkstemp(suffix=".mp4")
        os.close(fd)
        out = t.render_matrix(t.to_front(ref))
        h, w = out[0].shape[:2]
        vw = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*"mp4v"), 25.0, (w, h), False)
        for im in out:
            vw.write(im)
        vw.release()
        return tmp, tmp

    @staticmethod
    def _at_25fps(path):
        """The model reads 25 frames per second. The app's own recordings are re-timed to 25 fps,
        but a file from a phone or camera (--file) is often 30 fps, which makes speech look 20%
        slower. Re-time such a file and write it in gray like the app's recordings (30 fps webcam
        videos, one take: 12.2% words wrong as they are, 11.0% re-timed in gray, the app's own
        25 fps gray clips 10.2%; re-writing in colour cost more than it gained, 13.8%)."""
        import cv2
        cap = cv2.VideoCapture(path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        if abs(fps - 25.0) < 0.5:
            cap.release()
            return path, None
        frames = []
        while True:
            ok, img = cap.read()
            if not ok:
                break
            frames.append(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img)
        cap.release()
        if not frames:
            return path, None
        n_out = max(int(round(len(frames) / fps * 25.0)), 1)
        import tempfile
        fd, tmp = tempfile.mkstemp(suffix=".mp4")
        os.close(fd)
        h, w = frames[0].shape[:2]
        vw = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*"mp4v"), 25.0, (w, h), False)
        for k in range(n_out):
            vw.write(frames[min(int(round(k * fps / 25.0)), len(frames) - 1)])
        vw.release()
        return tmp, tmp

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
            self.confidence = self._agreement(ranked)
            vs = self._video([takes[0][0]], [self.tok(cands[0]) or [1]])[0]
            return cands[0], vs, cands
        self.confidence = None  # only measured for one take
        cands = list(dict.fromkeys(t for _, nb in takes for t, _ in nb))
        toks = [self.tok(c) or [1] for c in cands]
        vis = self._video([e for e, _ in takes], toks)
        lm = scoring.lm_scores(self.lm, toks, self.eos) if self.lm is not None else [0.0] * len(cands)
        bonus = [CONTACT_BONUS * sum(w in self.contacts for w in re.findall(r"[a-z']+", c.lower()))
                 for c in cands] if self.contacts else [0.0] * len(cands)
        tot = [v + LM_WEIGHT * l + b for v, l, b in zip(vis, lm, bonus)]
        order = sorted(range(len(cands)), key=lambda i: -tot[i])
        return cands[order[0]], vis[order[0]], [cands[i] for i in order]

    @staticmethod
    def _agreement(ranked):
        """Share of the n-best probability on guesses with the same words as the best."""
        if not ranked:
            return None
        words = lambda t: re.sub(r"[^a-z0-9' ]", "", t.lower()).split()
        top = max(sc for _, sc in ranked)
        p = [math.exp(sc - top) for _, sc in ranked]
        best = words(ranked[0][0])
        return sum(pi for (t, _), pi in zip(ranked, p) if words(t) == best) / sum(p)

    def decode_takes(self, takes, use_phrases=True):
        """takes: [(enc, nbest or None)]. Returns (text, used_phrase_or_list_item)."""
        encs = [e for e, _ in takes]
        self.confidence = None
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
            n = len(encs)
            chosen = None
            if self.phrases:
                vs = self._video(encs, [t for _, t in self.phrases])
                ref = self._phrase_reference()
                if ref:  # rule R1: magnet-corrected choice, LM-aware comparison with the free guess
                    adj = [v - PHRASE_MAGNET * n * r for v, r in zip(vs, ref)]
                    j = max(range(len(adj)), key=adj.__getitem__)
                    free_lm = scoring.lm_scores(self.lm, [self.tok(free) or [1]], self.eos)[0] if self.lm else 0.0
                    if vs[j] + PHRASE_BONUS * n >= free_vs + LM_WEIGHT * free_lm:
                        chosen = self.phrases[j][0]
                else:  # no reference clips yet: the older margin rule
                    j = max(range(len(vs)), key=vs.__getitem__)
                    if vs[j] >= free_vs - self.phrase_margin * n:
                        chosen = self.phrases[j][0]
            if chosen is None and self.templates:
                best_t, best_s = None, -1e30
                for slots in self.templates:
                    text, s = scoring.template_decode(self.model, self.tok, encs, slots, ctc_weight=CTC_WEIGHT)
                    if s > best_s:
                        best_t, best_s = text, s
                if best_s >= free_vs - self.phrase_margin * n:
                    chosen = best_t
            if chosen is not None:
                key = lambda t: re.sub(r"[^a-z0-9 ]", "", t.lower()).split()
                self.alternatives = [chosen] + [a for a in self.alternatives if key(a) != key(chosen)][:N_ALTERNATIVES - 1]
                return chosen, True
            return free, False

    def decode(self, enc, use_phrases=True):
        """One take. Returns (text, used_phrase_or_list_item: bool)."""
        return self.decode_takes([(enc, None)], use_phrases)

    def transcribe(self, path, use_phrases=True, landmarks=None):
        """Start a new utterance from one video file."""
        self.takes = []
        enc = self.encode_file(path, landmarks)
        out = self.decode_takes([(enc, None)], use_phrases)
        if not self.takes:  # list mode does not need n-best lists
            self.takes = [(enc, None)]
        return out

    def again(self, path, use_phrases=True, landmarks=None):
        """Another recording of the SAME utterance: read all takes together."""
        enc = self.encode_file(path, landmarks)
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
