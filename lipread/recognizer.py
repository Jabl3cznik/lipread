"""Turns video clips into text. Used by the app, the setup report and tests.

Options (all measured in tests, see docs/benchmarks.md):
  weights   - a personal model made by tools/personalize.py
  fast      - smaller beam search: ~2.7x faster, ~2 points less accurate
  mirror    - also read the mirrored video and average (no clear gain in tests)
  phrases   - a phrasebook: if one of the person's own phrases fits the lips
              about as well as the free guess, type the phrase exactly
  templates - sentence patterns such as  {call|text} {Anna|Tom} {now|tonight};
              the best-fitting sentence of each pattern is treated like a phrase
              (GRID robot sentences: free reading 101% WER -> patterns 20%)
  contacts  - names (one per line) that get a small bonus inside sentences
  learned   - a file of texts the app typed before ("learned phrases", the app keeps
              it up to date with learn()/forget()): they compete like phrasebook
              phrases but with no bonus, so a sentence said again is typed the same
              way. Needs reference clips (the setup recordings).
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
import threading

import torch

from lipread import scoring

MODEL_CONFIG = os.path.join("configs", "LRS3_V_WER19.1.ini")
LM = ("benchmarks/LRS3/language_models/lm_en_subword/model.pth",
      "benchmarks/LRS3/language_models/lm_en_subword/model.json")
SPM = os.path.join("benchmarks", "spm", "unigram5000.model")
# A phrase is used if its video score is at most this much (per take) below the
# free guess. Higher = phrases used more often (more help, but more wrong picks).
PHRASE_MARGIN = 10.0
CONTACT_BONUS = 4.0   # tested 2/4/8: 4 balances names found vs names wrongly inserted
MAGNET = 1.0          # strength of the 'magnet word' correction in list mode
# List mode with the person's own example recordings of the items (LipLearner-style):
# a new clip is also matched against them (encoder outputs, time-warped), and both scores
# are added after scaling: z(list score) + EXAMPLE_WEIGHT * z(example score). Person A,
# 37 words, examples cut from other sentences (tools/bench/own_examples.py): list mode
# 73% right -> 81% with 1 example per word, 87% with 2, 89% with 3, 94% with ~5.
# Through the app (tools/bench/own_examples_app.py): words with examples 65% -> 91%.
EXAMPLE_WEIGHT = 1.0
EXAMPLES_MAX = 10     # most examples used per item (each costs a few ms per reading)
EXAMPLES_FULL_ONLY = True  # use them only when every item has an example (see _examples)
# Phrasebook decision with reference clips (rule "R1", tests in tools/bench/phrasebook.py):
# pick the phrase with the best magnet-corrected score, use it if its video score
# + PHRASE_BONUS (per take) beats the free guess's video score + LM_WEIGHT * its
# language-model score. All 238 webcam clips, untuned model, 100% / 75% / 50% of
# the sentences in the phrasebook: old rule 13.7% / 19.5% / 24.1% WER,
# this rule 3.7% / 11.5% / 17.5% (phrases typed exactly right: 100% / 94% / 86%).
PHRASE_BONUS = 6.0
PHRASE_MAGNET = 1.0
# Learned phrases (texts typed before) use rule R1 with this bonus instead of PHRASE_BONUS.
# Replay of the 238 webcam clips in recording order, every typed text remembered
# (tools/bench/auto_phrasebook.py): bonus 0 -> sentences said before 13.4% -> 8.7% words
# wrong, new sentences 33.5% -> 33.9%; bonus 6 (as for the person's own phrasebook) hurt
# new sentences (35.0%) because typed texts are often wrong (only 14 of 35 picks right).
LEARNED_BONUS = 0.0
LEARNED_MAX = 100     # most recent learned texts kept (each costs ~6 ms per reading)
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
YAW_SKIP_MARGIN = 3.0  # see encode_file(yaw=...)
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
                 templates=None, frontalize=False, int8=True, learned=None, examples=None):
        self.reference_clips = sorted(reference_clips)
        self.lock = threading.RLock()  # the model is shared with the learned-phrase thread
        self._ref_encs = None     # encoder output of the reference clips (cached)
        self.frontalize = frontalize
        self.last_yaw = 0.0  # how far (degrees) the face in the last file was turned to the side
        from pipelines.pipeline import InferencePipeline
        from pipelines.model import get_beam_search_decoder
        self.device = device or torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.pipe = InferencePipeline(MODEL_CONFIG, detector="mediapipe", face_track=True, device=self.device)
        self.avsr = self.pipe.model
        self.model = self.avsr.model
        if weights:
            from lipread import profile_weights
            profile_weights.load_into(self.model, weights)  # changed tensors only, or a full model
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
        # faster search, same results (fast_decoding.py; LIPREAD_FAST=0 turns it off)
        from lipread import fast_decoding
        self.fast = fast_decoding.install(self.model.decoder, self.avsr.beam_search, nbest=40)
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
        self.word_list, self.word_ref, self.word_examples = [], None, []
        self.spelling, self.spell_takes, self.spell_reader = None, [], None
        self.context = self.ctx_scorer = None  # set_context: what was said before (context.py)
        self.ctx_weight, self.ctx_words, self.ctx_top, self.ctx_need_partner = 0.0, 0.0, 10, True
        if word_list:
            self.load_word_list(word_list, reference_clips, examples)
        self.learned, self.learned_ref, self.learned_path = [], {}, None
        self._learn_thread = None
        if learned:
            self.load_learned(learned)
        self.source = None        # what gave the last answer: free, phrasebook, learned, pattern, list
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
                raise SystemExit("This feature needs the tokenizer. Run:  python -m lipread.download")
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
    def _reference(self, path, items, refs, forms=None):
        """Average video score of each item (text, tokens) over the person's reference
        clips. Some items fit almost any mouth movement; subtracting this average
        stops them from winning too often. Cached next to `path`.
        forms: token lists of each item's ways of writing it (scored as the best)."""
        refs = sorted(refs)
        if not refs:
            return None
        if forms is not None and all(len(f) == 1 for f in forms):
            forms = None  # one form each: the same as before (and the same cache)
        names = [w for w, _ in items] if forms is None else [[w, f] for (w, _), f in zip(items, forms)]
        key = hashlib.sha1(json.dumps([names, refs, str(self.weights)]).encode()).hexdigest()[:12]
        cache = os.path.splitext(path)[0] + f".reference-{key}.json"
        if os.path.exists(cache):
            return json.load(open(cache))
        print(f"  computing the 'magnet' correction from {len(refs)} reference clips (once)...")
        encs = self._reference_encodings(refs)
        if not encs:
            return None
        sums = [0.0] * len(items)
        for enc in encs:
            sc = self._video([enc], [t for _, t in items]) if forms is None else self._list_scores([enc], forms, None)
            sums = [a + b for a, b in zip(sums, sc)]
        ref = [x / len(encs) for x in sums]
        json.dump(ref, open(cache, "w"))
        return ref

    def _reference_encodings(self, refs=None):
        """Encoder output of the reference clips, computed once per run."""
        if self._ref_encs is None:
            encs = []
            for clip in sorted(refs or self.reference_clips):
                try:
                    with self.lock:
                        encs.append(self.encode_file(clip))
                except Exception:
                    continue
            self._ref_encs = encs
        return self._ref_encs

    # -- learned phrases (what the app typed before) -----------------------------
    @staticmethod
    def _key(text):
        return " ".join(re.sub(r"[^a-z0-9' ]", " ", text.lower()).split())

    def load_learned(self, path):
        self.learned_path = path
        self.learned = []
        if os.path.exists(path):
            for line in self._lines(path):
                t = self.tok(line)
                if t and all(self._key(line) != self._key(p) for p, _ in self.learned):
                    self.learned.append((line, t))
        self.learned = self.learned[-LEARNED_MAX:]
        cache = self._learned_cache()
        if cache and os.path.exists(cache):
            try:
                self.learned_ref = json.load(open(cache))
            except ValueError:
                self.learned_ref = {}
        if not self.reference_clips:
            print("Learned phrases: off until the setup recordings exist (they are the reference).")
        else:
            print(f"Learned phrases: {len(self.learned)} texts typed before, from {path}")
            self._update_learned_refs()

    def _learned_cache(self):
        if not self.learned_path:
            return None
        key = hashlib.sha1(json.dumps([sorted(self.reference_clips), str(self.weights)]).encode()).hexdigest()[:12]
        return os.path.splitext(self.learned_path)[0] + f".reference-{key}.json"

    def _save_learned(self):
        with open(self.learned_path, "w", encoding="utf-8") as f:
            f.write("# texts the app typed (learned phrases; delete a line to forget it)\n")
            f.writelines(p + "\n" for p, _ in self.learned)

    def _update_learned_refs(self):
        """Magnet reference of new learned texts, in a background thread."""
        if not self.reference_clips or (self._learn_thread and self._learn_thread.is_alive()):
            return

        def run():
            while True:
                todo = [(p, t) for p, t in self.learned if self._key(p) not in self.learned_ref]
                if not todo:
                    break
                encs = self._reference_encodings()
                if not encs:
                    return
                sums = [0.0] * len(todo)
                for enc in encs:
                    with self.lock, torch.no_grad():
                        sums = [a + b for a, b in zip(sums, self._video([enc], [t for _, t in todo]))]
                for (p, _), s in zip(todo, sums):
                    self.learned_ref[self._key(p)] = s / len(encs)
                try:
                    json.dump(self.learned_ref, open(self._learned_cache(), "w"))
                except OSError:
                    pass

        self._learn_thread = threading.Thread(target=run, daemon=True)
        self._learn_thread.start()

    def learn(self, text):
        """Remember a typed text. Returns True if it was not known before (for forget())."""
        if not self.learned_path or not text.strip():
            return False
        k = self._key(text)
        if any(self._key(p) == k for p, _ in self.phrases):
            return False  # already in the person's own phrasebook
        old = [i for i, (p, _) in enumerate(self.learned) if self._key(p) == k]
        new = not old
        if old:
            item = self.learned.pop(old[0])  # most recent last
        else:
            t = self.tok(text)
            if not t:
                return False
            item = (text.strip(), t)
        self.learned = (self.learned + [item])[-LEARNED_MAX:]
        self._save_learned()
        self._update_learned_refs()
        return new

    def forget(self, text):
        """Drop a learned text (the person pressed F10: the reading was wrong)."""
        k = self._key(text)
        before = len(self.learned)
        self.learned = [(p, t) for p, t in self.learned if self._key(p) != k]
        if len(self.learned) != before and self.learned_path:
            self._save_learned()

    # -- list mode -------------------------------------------------------
    def _items(self, path):
        """List lines: 'name', or 'name = form | form ...' (other ways of writing it, e.g.
        'c = c | see | sea' or 'b = b | bee | bravo'): the item scores as its best-fitting
        form. Returns [(name, [form texts], [token list per form])]."""
        out = []
        for line in self._lines(path):
            name, eq, rest = line.partition("=")
            name = name.strip()
            texts = [f.strip() for f in rest.split("|") if f.strip()] if eq else [name]
            pairs = [(f, t) for f, t in ((f, self.tok(f)) for f in texts) if t]
            if name and pairs:
                out.append((name, [f for f, _ in pairs], [t for _, t in pairs]))
        return out

    def load_word_list(self, path, reference_clips=(), examples=None):
        items = self._items(path)
        self.word_list = [(w, ts[0]) for w, _, ts in items]
        self.word_forms = [ts for _, _, ts in items]
        self.word_form_texts = [fs for _, fs, _ in items]
        print(f"List mode: {len(self.word_list)} items from {path}")
        self.word_ref = self._reference(path, self.word_list, reference_clips, self.word_forms)
        if self.word_ref is None:
            print("  (no reference clips yet - record the setup for the 'magnet word' correction)")
        self.word_examples = self._examples(path, examples or {})

    def load_spelling(self, path, examples=None, cache_base=None):
        """Spelling inside dictation: a list read only when asked (spell()), with the same
        model, magnet correction (the setup recordings) and own examples as list mode.
        Those two are worked out in the background (once; cached at cache_base, default
        next to the list); until then letters are read without them."""
        items = self._items(path)
        names, texts, forms = [w for w, _, _ in items], [f for _, f, _ in items], [t for _, _, t in items]
        self.spelling = {"names": names, "forms": forms, "ref": None, "examples": None}
        print(f"Spelling: {len(names)} items from {path}")
        base = cache_base or path

        def prepare():
            try:
                ref = self._reference(base, [(w, f[0]) for w, f in zip(names, forms)], self.reference_clips, forms)
                ex = self._examples(base, examples or {}, names, texts)
                self.spelling.update(ref=ref, examples=ex)
            except Exception as e:
                print(f"  (spelling: no magnet correction / own examples: {e})")
        self._spell_thread = threading.Thread(target=prepare, daemon=True)
        self._spell_thread.start()

    def use_spell_reader(self, reader):
        """Spell with another Recognizer (its own model, e.g. tuned on the person's alphabet
        recordings, and its own load_spelling); dictation keeps this one's model."""
        self.spell_reader, self.spelling = reader, reader.spelling

    def _list_scores(self, encs, forms, ref):
        """Video score of each item (its best form), added up over takes, minus the magnet
        reference (scaled by the number of takes)."""
        flat = [t for ts in forms for t in ts]
        v = self._video(encs, flat)
        sc, k = [], 0
        for ts in forms:
            sc.append(max(v[k:k + len(ts)]))
            k += len(ts)
        if ref:
            sc = [x - MAGNET * len(encs) * r for x, r in zip(sc, ref)]
        return sc

    def read_list(self, encs, names, forms, ref=None, examples=None):
        """The items of a list, best first (list mode and spelling)."""
        sc = self._list_scores(encs, forms, ref)
        if examples and any(examples):
            sc = self._with_examples(sc, self._example_scores(encs, examples))
        return [names[i] for i in sorted(range(len(sc)), key=lambda i: -sc[i])]

    def _examples(self, path, examples, names=None, form_texts=None):
        """Encoder outputs of the person's own recordings of each list item
        (examples: {clip path: text}, matched to the item's name or any of its forms);
        cached next to the list file. Default: the list-mode list."""
        if names is None:
            names = [w for w, _ in self.word_list]
            form_texts = getattr(self, "word_form_texts", None)
        key = lambda t: " ".join(re.findall(r"[a-z0-9']+", t.lower()))
        want = {}
        for i, w in enumerate(names):
            for t in [w] + list((form_texts or [[]] * len(names))[i]):
                want.setdefault(key(t), i)
        clips = sorted((p, want[key(t)]) for p, t in examples.items() if key(t) in want and os.path.exists(p))
        out = [[] for _ in names]
        if not clips:
            return out
        h = hashlib.sha1(json.dumps([clips, str(self.weights)]).encode()).hexdigest()[:12]
        cache = os.path.splitext(path)[0] + f".examples-{h}.pt"
        encs = torch.load(cache, weights_only=True) if os.path.exists(cache) else {}
        todo = [p for p, _ in clips if p not in encs]
        if todo:
            print(f"  reading {len(todo)} of your own example recordings of the list items (once)...")
            for p in todo:
                try:
                    with self.lock:
                        e = self.encode_file(p)
                    e = e if e.dim() == 2 else e[0]
                    encs[p] = torch.nn.functional.normalize(e.float(), dim=-1).half()
                except Exception:
                    encs[p] = None
            torch.save(encs, cache)
        for p, i in clips[::-1]:  # newest file names last: keep the most recent examples
            if encs.get(p) is not None and len(out[i]) < EXAMPLES_MAX:
                out[i].append(encs[p].float().numpy())
        n = sum(1 for x in out if x)
        print(f"  own examples: {sum(len(x) for x in out)} recordings of {n} of the {len(out)} items")
        if n < len(out) and EXAMPLES_FULL_ONLY:
            # Items without examples lose against those with them: through the app (person A,
            # 47 of 63 words with examples) the words with examples went 65% -> 91% right but
            # those without 82% -> ~32%. So examples are used only when every item has one.
            missing = [w for w, x in zip(names, out) if not x]
            print(f"  not used until every item has one - record these too: {', '.join(missing[:15])}"
                  + (" ..." if len(missing) > 15 else ""))
            return [[] for _ in out]
        return out

    @staticmethod
    def _with_examples(sc, ex):
        """z(list score) + EXAMPLE_WEIGHT * z(example score); items without examples get
        the average example score."""
        def z(v):
            m = sum(v) / len(v)
            sd = math.sqrt(sum((x - m) ** 2 for x in v) / len(v)) or 1.0
            return [(x - m) / sd for x in v]
        have = [x for x in ex if x is not None]
        zs = z(sc)
        if len(have) < 2:
            return zs
        m = sum(have) / len(have)
        ze = z([x if x is not None else m for x in ex])
        return [a + EXAMPLE_WEIGHT * b for a, b in zip(zs, ze)]

    def _example_scores(self, encs, examples=None):
        """Per list item: -(distance to its nearest own example), averaged over takes;
        None for items without examples. Default: the list-mode list."""
        examples = self.word_examples if examples is None else examples
        out = [None] * len(examples)
        qs = [torch.nn.functional.normalize((e if e.dim() == 2 else e[0]).float(), dim=-1).numpy() for e in encs]
        for i, exs in enumerate(examples):
            if exs:
                out[i] = -sum(min(scoring.dtw_distance(q, x) for x in exs) for q in qs) / len(qs)
        return out

    # -- reading ---------------------------------------------------------
    def encode_file(self, path, landmarks=None, yaw=None):
        """landmarks: the face points of every frame of `path`, if the app already found
        them while recording (LiveFaces); found here otherwise.
        yaw: how far the face was turned, if the app measured it while recording (LiveFaces):
        clearly not turned (YAW_SKIP_MARGIN below FRONT_MIN_YAW) skips the turn check here.
        The clip is decoded once (read_frames) and the frames are shared by the turn check,
        the face finder and the mouth crop, which used to decode the file one to three times
        each (the same pixels, so the same result)."""
        path, tmp = self._at_25fps(path)
        tmp2 = None
        try:
            video = read_frames(path)
            if self.frontalize and yaw is not None and abs(yaw) < FRONT_MIN_YAW - YAW_SKIP_MARGIN:
                self.last_yaw = yaw
            elif self.frontalize:
                path, tmp2 = self._to_front(path, video)
                if tmp2:
                    video = read_frames(path)
            if tmp or tmp2 or landmarks is None:  # other frames than the ones recorded
                landmarks = self._find_faces(video)
            video = self._mouth_crop(video, landmarks)
        finally:
            for t in (tmp, tmp2):
                if t:
                    os.remove(t)
        return self.encode_video(video)

    def _find_faces(self, video):
        """The pipeline's LandmarksDetector.__call__, on frames already decoded."""
        det = self.pipe.landmarks_detector
        landmarks = det.detect(video, det.full_range_detector)
        if all(lm is None for lm in landmarks):
            landmarks = det.detect(video, det.short_range_detector)
            assert any(lm is not None for lm in landmarks), "Cannot detect any frames in the video"
        return landmarks

    def _mouth_crop(self, video, landmarks):
        """The pipeline's dataloader.load_data (video), on frames already decoded."""
        dl = self.pipe.dataloader
        video = torch.tensor(dl.video_process(video, landmarks))
        return dl.video_transform(video) if dl.transform else video

    def _to_front(self, path, frames=None):
        """See to_front(). Returns (path to read, temporary file or None)."""
        path, tmp, self.last_yaw = to_front(path, frames)
        return path, tmp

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

    def nbest_with_letters(self, enc, letters, beam=None):
        """Beam search that only allows sentences whose words start with `letters`
        (one per word, '?' = any): the person types the first letters as a hint."""
        if getattr(self, "_letters_search", None) is None:
            from espnet.nets.batch_beam_search import BatchBeamSearch
            bs = self.avsr.beam_search
            scorers = dict(bs.full_scorers)
            scorers.update(bs.part_scorers)
            self._letters = scoring.InitialsScorer(bs.token_list, bs.eos)
            scorers["letters"] = self._letters
            weights = dict(bs.weights)
            weights["letters"] = 1.0
            # pre-select tokens by the full score (it includes the letter rule), not the
            # decoder alone, or the rule would leave almost nothing to choose from
            self._letters_search = BatchBeamSearch(
                beam_size=beam or bs.beam_size, vocab_size=bs.n_vocab, weights=weights, scorers=scorers,
                sos=bs.sos, eos=bs.eos, token_list=bs.token_list, pre_beam_score_key="full").eval()
            if self.fast:
                from lipread import fast_decoding
                fast_decoding.exact_stop(self._letters_search, nbest=40)
                fast_decoding.vectorize(self._letters_search)
        self._letters.set(letters)
        with torch.no_grad():
            hyps = self._letters_search(enc)
        return [(self._text(h), float(h.score)) for h in hyps[:40]]

    def with_letters(self, letters):
        """Read the last utterance again (all its takes), allowing only sentences whose
        words start with `letters`. Returns the text, or None if there is nothing to read."""
        if not self.takes or not letters.strip():
            return None
        with self.lock:
            encs = [e for e, _ in self.takes]
            cands = list(dict.fromkeys(t for e in encs for t, _ in self.nbest_with_letters(e, letters)))
            if not cands:
                return None
            if len(encs) == 1:
                return cands[0]
            toks = [self.tok(c) or [1] for c in cands]  # several takes: their evidence added up
            vis = self._video(encs, toks)
            lm = scoring.lm_scores(self.lm, toks, self.eos) if self.lm is not None else [0.0] * len(cands)
            tot = [v + LM_WEIGHT * l for v, l in zip(vis, lm)]  # as _free() for several takes
            return cands[max(range(len(cands)), key=tot.__getitem__)]

    def set_context(self, context, scorer, weight, words=0.0, top=10, need_partner=True):
        """Re-rank the best `top` free guesses by how well they follow what was said before:
        + weight * log P(guess | context) + words * number of words (context.Context /
        context.Scorer). need_partner: only once the other person has said something (your own
        sentences and the topic alone gave no gain; docs/benchmarks.md, "Context: what was said before")."""
        self.context, self.ctx_scorer = context, scorer
        self.ctx_weight, self.ctx_words, self.ctx_top, self.ctx_need_partner = weight, words, top, need_partner

    def _context_rerank(self, cands, tot):
        """cands sorted best first with totals tot -> cands with the best `top` re-ranked by the
        context (unchanged when there is no context, the model is still loading, or it is off)."""
        ctx, sc = self.context, self.ctx_scorer
        if ctx is None or sc is None or not self.ctx_weight or not sc.ready:
            return cands
        if self.ctx_need_partner and ctx.last_partner() is None:
            return cands
        first = {}
        for i, c in enumerate(cands):  # the best `top` distinct texts
            if c not in first and len(first) < self.ctx_top:
                first[c] = i
        head, tot = list(first), [tot[i] for i in first.values()]
        rest = [c for c in cands if c not in first]
        try:
            lp = sc.score(ctx.prompt(), head)
        except Exception as e:  # never lose a reading over the context
            print(f"  (context not used: {e})")
            return cands
        if lp is None:
            return cands
        new = [t + self.ctx_weight * l + self.ctx_words * len(c.split()) for t, l, c in zip(tot, lp, head)]
        return [head[i] for i in sorted(range(len(head)), key=lambda i: -new[i])] + rest

    def _free(self, takes):
        """Best free guess over all takes: (text, video score, alternatives)."""
        if len(takes) == 1:
            ranked = sorted(takes[0][1], key=lambda x: -x[1])
            cands = [t for t, _ in ranked]
            self.confidence = self._agreement(ranked)  # (measured on the reading alone)
            cands = self._context_rerank(cands, [s for _, s in ranked])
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
        ranked = self._context_rerank([cands[i] for i in order], [tot[i] for i in order])
        return ranked[0], vis[cands.index(ranked[0])], ranked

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
                forms = getattr(self, "word_forms", None) or [[t] for _, t in self.word_list]
                ranked = self.read_list(encs, [w for w, _ in self.word_list], forms, self.word_ref, self.word_examples)
                self.alternatives = ranked[:N_ALTERNATIVES]
                self.source = "list"
                return self.alternatives[0], True
            takes = [(e, nb if nb is not None else self._nbest(e)) for e, nb in takes]
            self.takes = takes
            free, free_vs, alts = self._free(takes)
            self.alternatives = alts[:N_ALTERNATIVES]
            self.source = "free"
            learned = [(p, t, self.learned_ref[self._key(p)]) for p, t in self.learned
                       if self._key(p) in self.learned_ref] if use_phrases else []
            if not use_phrases or not (self.phrases or self.templates or learned):
                return free, False
            n = len(encs)
            chosen = None
            ref = self._phrase_reference() if self.phrases else None
            # candidates: (text, tokens, bonus, magnet reference or None, source)
            cand = [(p, t, PHRASE_BONUS, ref[i] if ref else None, "phrasebook")
                    for i, (p, t) in enumerate(self.phrases)]
            cand += [(p, t, LEARNED_BONUS, r, "learned") for p, t, r in learned]
            if cand:
                vs = self._video(encs, [c[1] for c in cand])
                with_ref = [i for i, c in enumerate(cand) if c[3] is not None]
                if with_ref:  # rule R1: magnet-corrected choice, LM-aware comparison with the free guess
                    j = max(with_ref, key=lambda i: vs[i] - PHRASE_MAGNET * n * cand[i][3])
                    free_lm = scoring.lm_scores(self.lm, [self.tok(free) or [1]], self.eos)[0] if self.lm else 0.0
                    if vs[j] + cand[j][2] * n >= free_vs + LM_WEIGHT * free_lm:
                        chosen, self.source = cand[j][0], cand[j][4]
                else:  # no reference clips yet: the older margin rule (own phrasebook only)
                    j = max(range(len(vs)), key=vs.__getitem__)
                    if vs[j] >= free_vs - self.phrase_margin * n:
                        chosen, self.source = cand[j][0], cand[j][4]
            if chosen is None and self.templates:
                best_t, best_s = None, -1e30
                for slots in self.templates:
                    text, s = scoring.template_decode(self.model, self.tok, encs, slots, ctc_weight=CTC_WEIGHT)
                    if s > best_s:
                        best_t, best_s = text, s
                if best_s >= free_vs - self.phrase_margin * n:
                    chosen, self.source = best_t, "pattern"
            if chosen is not None:
                key = lambda t: re.sub(r"[^a-z0-9 ]", "", t.lower()).split()
                self.alternatives = [chosen] + [a for a in self.alternatives if key(a) != key(chosen)][:N_ALTERNATIVES - 1]
                return chosen, True
            return free, False

    def decode(self, enc, use_phrases=True):
        """One take. Returns (text, used_phrase_or_list_item: bool)."""
        return self.decode_takes([(enc, None)], use_phrases)

    def _encoding(self, path, landmarks, yaw, enc):
        """enc: the encoder output, if the app already made it while recording
        (live_reader.LiveEncoder); read from the file otherwise."""
        if enc is None:
            return self.encode_file(path, landmarks, yaw)
        self.last_yaw = yaw if yaw is not None else 0.0
        return enc

    def transcribe(self, path, use_phrases=True, landmarks=None, yaw=None, enc=None):
        """Start a new utterance from one video file."""
        with self.lock:
            self.takes = []
            enc = self._encoding(path, landmarks, yaw, enc)
            out = self.decode_takes([(enc, None)], use_phrases)
            if not self.takes:  # list mode does not need n-best lists
                self.takes = [(enc, None)]
            return out

    def again(self, path, use_phrases=True, landmarks=None, yaw=None, enc=None):
        """Another recording of the SAME utterance: read all takes together."""
        with self.lock:
            enc = self._encoding(path, landmarks, yaw, enc)
            takes = [(e, nb) for e, nb in self.takes] + [(enc, None)]
            out = self.decode_takes(takes, use_phrases)
            self.takes = takes if self.word_list else self.takes
            return out

    def spell(self, path, again=False, landmarks=None, yaw=None):
        """One spelled letter (spelling list, load_spelling). again: another take of the
        same letter, read together with the earlier ones (F10). Returns the item's name."""
        if self.spell_reader is not None:  # a model tuned on the person's letters (use_spell_reader)
            r = self.spell_reader
            name = r.spell(path, again, landmarks, yaw)
            self.alternatives, self.source, self.confidence, self.last_yaw = r.alternatives, r.source, None, r.last_yaw
            return name
        with self.lock:
            enc = self.encode_file(path, landmarks, yaw)
            self.spell_takes = (self.spell_takes if again else []) + [enc]
            sp = self.spelling
            ranked = self.read_list(self.spell_takes, sp["names"], sp["forms"], sp["ref"], sp["examples"])
            self.alternatives, self.source, self.confidence = ranked[:N_ALTERNATIVES], "spelling", None
            return ranked[0]

    def transcribe_takes(self, paths, use_phrases=True):
        """Several recordings of the same utterance at once."""
        text = self.transcribe(paths[0], use_phrases)
        for p in paths[1:]:
            text = self.again(p, use_phrases)
        return text

    def __call__(self, path):
        """Free lip reading of a video file, no phrasebook (used by the setup report)."""
        return self.transcribe(path, use_phrases=False)[0]


def read_frames(path):
    """All frames of a video as RGB, (T, H, W, 3) uint8: the same pixels as
    torchvision.io.read_video (the reader's own way; both decode with PyAV) and as OpenCV's
    VideoCapture (checked on the test clips), read faster."""
    import av
    import numpy as np
    with av.open(path) as c:
        s = c.streams.video[0]
        s.thread_type = "AUTO"
        frames = [f.to_ndarray(format="rgb24") for f in c.decode(s)]
    return np.stack(frames) if frames else np.zeros((0, 1, 1, 3), np.uint8)


def turn_angle(meshes):
    """How far the face is turned (yaw, degrees, 0 = facing the camera) from face-mesh points
    of some frames (face_turn.landmarks; None where no face), or None without any face."""
    import numpy as np
    from lipread import face_turn
    lms = [m for m in meshes if m is not None]
    if not lms:
        return None
    ref = face_turn.front_reference()
    return float(face_turn.head_angles(np.median(lms, 0))[0] - face_turn.head_angles(ref)[0])


def to_front(path, frames=None):
    """Someone facing the camera from the side (camera beside the screen): turn the face
    in the video back to the front (face_turn.py) when it is turned at least FRONT_MIN_YAW.
    Used for reading and for tuning (tools/personalize.py), so both see the same faces.
    frames: the clip already decoded (read_frames), to save decoding it again.
    Returns (path to read, temporary file or None, yaw in degrees)."""
    import cv2
    from lipread import face_turn
    if frames is not None:
        frames = [cv2.cvtColor(img, cv2.COLOR_RGB2GRAY) for img in frames]
    else:
        cap = cv2.VideoCapture(path)
        frames = []
        while True:
            ok, img = cap.read()
            if not ok:
                break
            frames.append(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img)
        cap.release()
    # quick look first (every 5th frame, ~0.1 s): most faces are not turned
    yaw = turn_angle(face_turn.landmarks(frames[::5]))
    if yaw is None:  # no face found: leave it to the normal face tracker
        return path, None, 0.0
    ref = face_turn.front_reference()
    if abs(yaw) < FRONT_MIN_YAW:
        return path, None, yaw
    try:
        t = face_turn.Turner(frames)
    except ValueError:
        return path, None, yaw
    import tempfile
    fd, tmp = tempfile.mkstemp(suffix=".mp4")
    os.close(fd)
    out = t.render_matrix(t.to_front(ref))
    h, w = out[0].shape[:2]
    vw = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*"mp4v"), 25.0, (w, h), False)
    for im in out:
        vw.write(im)
    vw.release()
    return tmp, tmp, yaw
