"""First-time setup: record every English sound for a new user.

For each of the 44 sounds of English the user records three short clips:
  1. the sound on its own        (used for the report)
  2. an example word             (used for the report and for tuning)
  3. a sentence full of that sound (used for tuning)

Clips are saved per user in data/profiles/<user>/. Afterwards a report shows
which sounds the lip reader recognises well for this person, and
tools/personalize.py can tune the model on the recordings.
"""
import json
import os
import time

# visibility: how much of the sound shows on the lips, for everyone
#   easy   - lips close, round or touch the teeth (p, f, sh, oo ...)
#   medium - tongue tip / teeth / jaw opening (t, s, th, ee ...)
#   hard   - made at the back of the mouth, almost invisible (k, g, ng, h)
SOUNDS = [
    # ---- consonants ----
    ("p",  "pen",      "Peter packed a pink paper bag",               "easy",   "close your lips, then pop them open: p"),
    ("b",  "bat",      "Bob bought a big blue box",                   "easy",   "close your lips, then open with voice: b"),
    ("m",  "man",      "My mother makes many muffins",                "easy",   "close your lips and hum: mmm"),
    ("f",  "fish",     "Fred found four fresh figs",                  "easy",   "top teeth on your lower lip, blow: fff"),
    ("v",  "van",      "Vicky visited a very old village",            "easy",   "top teeth on your lower lip, with voice: vvv"),
    ("w",  "wet",      "We walked with Will in the wet woods",        "easy",   "round your lips, then open: w"),
    ("r",  "red",      "Ray ran around the red barn",                 "easy",   "lips slightly round, tongue curled back: rrr"),
    ("ʃ",  "shoe",     "She should wash her shoes",                   "easy",   "lips pushed forward, hiss: shhh"),
    ("ʒ",  "pleasure", "Measure the treasure, it is a pleasure",      "easy",   "like sh but with voice: zhhh"),
    ("tʃ", "check",    "Check the cheap chair in the kitchen",        "easy",   "lips forward, short: ch"),
    ("dʒ", "judge",    "The judge enjoyed the orange juice",          "easy",   "lips forward, short, with voice: j"),
    ("θ",  "thin",     "I think three things are worth it",           "medium", "tongue between your teeth, blow: thhh"),
    ("ð",  "this",     "This is the father of the other boy",         "medium", "tongue between your teeth, with voice: th"),
    ("t",  "top",      "Tom took two tickets to town",                "medium", "tongue tip behind top teeth, short: t"),
    ("d",  "dog",      "David drove his dad downtown",                "medium", "tongue tip behind top teeth, with voice: d"),
    ("s",  "sun",      "Sam sells six small sandwiches",              "medium", "teeth close together, hiss: sss"),
    ("z",  "zoo",      "The lazy zebra at the zoo is dozing",         "medium", "teeth close together, buzz: zzz"),
    ("n",  "no",       "Nina never needs a new name",                 "medium", "tongue tip behind top teeth, hum: nnn"),
    ("l",  "leg",      "Lucy likes the little yellow lamp",           "medium", "tongue tip up behind top teeth: lll"),
    ("j",  "yes",      "Yes, your young friend used my yard",         "medium", "like the start of yes: y"),
    ("k",  "kite",     "Kate keeps a cookie in the kitchen",          "hard",   "back of the tongue up, short: k"),
    ("g",  "gift",     "Greg gave the girl a green gift",             "hard",   "back of the tongue up, with voice: g"),
    ("ŋ",  "sing",     "We were singing and dancing all evening",     "hard",   "like the end of sing: ng"),
    ("h",  "hat",      "Harry has a huge house on the hill",          "hard",   "open mouth, breathe out: h"),
    # ---- vowels ----
    ("iː", "see",      "We need to see the sea",                      "medium", "wide smile: ee"),
    ("ɪ",  "sit",      "Jim will sit in the big ship",                "medium", "short, relaxed smile: i"),
    ("e",  "bed",      "Ben left ten red pens",                       "medium", "mouth half open: e"),
    ("æ",  "cat",      "The fat cat sat on a black mat",              "easy",   "mouth wide open, jaw down: a"),
    ("ɑː", "car",      "Park the car in the dark yard",               "easy",   "mouth open, long: ah"),
    ("ɒ",  "hot",      "Tom got a lot of hot dogs",                   "easy",   "mouth open, lips a little round: o"),
    ("ɔː", "saw",      "I saw a tall horse walk",                     "easy",   "lips round, long: aw"),
    ("ʊ",  "book",     "Look at the good book I took",                "easy",   "lips loosely round, short: u"),
    ("uː", "food",     "Sue put blue shoes in the room",              "easy",   "lips very round and forward: oo"),
    ("ʌ",  "cup",      "The young duck ran under the bus",            "medium", "mouth relaxed, half open: uh"),
    ("ɜː", "bird",     "The early bird heard the first word",         "medium", "lips relaxed, long: er"),
    ("ə",  "about",    "Amanda went to Canada again",                 "medium", "very short, relaxed: uh"),
    ("eɪ", "day",      "They play the same game every day",           "medium", "e sliding to ee: ay"),
    ("aɪ", "my",       "I like my white bike",                        "easy",   "wide open sliding to a smile: eye"),
    ("ɔɪ", "boy",      "The boy enjoyed his noisy toy",               "easy",   "round lips sliding to a smile: oy"),
    ("aʊ", "now",      "The brown cow is out of the house now",       "easy",   "wide open sliding to round lips: ow"),
    ("əʊ", "go",       "Joe goes home alone by boat",                 "easy",   "relaxed sliding to round lips: oh"),
    ("ɪə", "near",     "The deer came near here this year",           "medium", "i sliding to uh: ear"),
    ("eə", "hair",     "Claire shared her pear on the stairs",        "medium", "e sliding to uh: air"),
    ("ʊə", "tour",     "The tourist was sure about the tour",         "easy",   "round lips sliding to uh: oor"),
]

STEPS = ("sound", "word", "sentence")
MIN_SECONDS = {"sound": 0.3, "word": 0.4, "sentence": 1.0}


def profile_dir(user):
    safe = "".join(c for c in user if c.isalnum() or c in "-_") or "default"
    return os.path.abspath(os.path.join("data", "profiles", safe))


def status(user):
    """'done', 'skipped' or 'new'"""
    d = profile_dir(user)
    for s in ("done", "skipped"):
        if os.path.exists(os.path.join(d, s)):
            return s
    return "new"


class Enrollment:
    def __init__(self, user):
        self.user = user
        self.dir = profile_dir(user)
        self.clip_dir = os.path.join(self.dir, "clips")
        os.makedirs(self.clip_dir, exist_ok=True)
        self.progress_file = os.path.join(self.dir, "progress.json")
        self.pos = 0          # index into the flat list of (sound, step)
        self.skipped = []     # sound indexes the user skipped
        self.started = False  # False while the welcome screen is shown
        self.last_saved = None
        if os.path.exists(self.progress_file):
            p = json.load(open(self.progress_file, encoding="utf-8"))
            self.pos, self.skipped = p["pos"], p["skipped"]
            self.started = self.pos > 0

    # -- state -----------------------------------------------------------
    @property
    def total(self):
        return len(SOUNDS) * len(STEPS)

    @property
    def finished(self):
        return self.pos >= self.total

    def current(self):
        i, s = divmod(self.pos, len(STEPS))
        return i, STEPS[s]

    def _save_progress(self):
        json.dump({"pos": self.pos, "skipped": self.skipped},
                  open(self.progress_file, "w", encoding="utf-8"))

    def clip_name(self, i, step):
        return f"{i + 1:02d}_{step}"

    # -- actions ---------------------------------------------------------
    def start(self):
        self.started = True

    def skip_setup(self):
        open(os.path.join(self.dir, "skipped"), "w").close()

    def skip_sound(self):
        i, _ = self.current()
        if i not in self.skipped:
            self.skipped.append(i)
        self.pos = (i + 1) * len(STEPS)
        self._save_progress()
        self._check_done()

    def redo(self):
        """Go back to the clip saved last."""
        if self.last_saved is not None:
            self.pos = self.last_saved
            self.last_saved = None
            self._save_progress()

    def save(self, frames, retime, write_clip):
        """frames: list of (timestamp, gray image). Returns a message for the user."""
        if self.finished or not self.started:
            return None
        i, step = self.current()
        if frames[-1][0] - frames[0][0] < MIN_SECONDS[step]:
            return "Too short - try again"
        ipa, word, sentence, _, _ = SOUNDS[i]
        name = self.clip_name(i, step)
        path = os.path.join(self.clip_dir, name + ".mp4")
        write_clip(retime(frames), path)
        text = {"sound": "", "word": word, "sentence": sentence}[step]
        self._write_index(name, path, ipa, step, text)
        self.last_saved = self.pos
        self.pos += 1
        self._save_progress()
        self._check_done()
        return f"Saved {name}"

    def _write_index(self, name, path, ipa, step, text):
        """clips.tsv lists every clip (last take wins); manifest.tsv is for tuning."""
        index = os.path.join(self.dir, "clips.tsv")
        rows = {}
        if os.path.exists(index):
            for l in open(index, encoding="utf-8"):
                if l.strip():
                    rows[l.split("\t")[0]] = l.rstrip("\n")
        rows[name] = f"{name}\t{path}\t{ipa}\t{step}\t{text}"
        with open(index, "w", encoding="utf-8") as f:
            for k in sorted(rows):
                f.write(rows[k] + "\n")
        with open(os.path.join(self.dir, "manifest.tsv"), "w", encoding="utf-8") as f:
            for k in sorted(rows):
                n, p, _, st, t = rows[k].split("\t")
                if st != "sound":
                    f.write(f"{self.user}_{n}\t{p}\t{t}\n")

    def _check_done(self):
        if self.finished:
            open(os.path.join(self.dir, "done"), "w").close()

    # -- screen text -----------------------------------------------------
    def lines(self):
        """Lines to draw on the camera window: (text, size)."""
        if not self.started:
            return [("First-time setup for: " + self.user, 0.7),
                    ("Record the 44 English sounds (about 15 minutes).", 0.6),
                    ("This teaches the app how YOUR lips move.", 0.6),
                    ("F9 = begin  |  S = skip setup", 0.7)]
        if self.finished:
            return [("Setup finished - thank you!", 0.8),
                    ("Your report is being made (see the black window).", 0.6)]
        i, step = self.current()
        ipa, word, sentence, _, how = SOUNDS[i]
        n = STEPS.index(step) + 1
        task = {"sound": f"Make the sound on its own:  {how}",
                "word": f"Say the word:  {word}",
                "sentence": f"Say the sentence:  {sentence}"}[step]
        return [(f"Sound {i + 1}/{len(SOUNDS)}:  /{ipa}/  as in  '{word}'", 0.75),
                (f"Step {n}/3 - {task}", 0.6),
                ("F9 = record/stop  |  R = redo last  |  N = skip sound  |  Q = pause", 0.5)]


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------
def make_report(user, transcribe):
    """transcribe(path) -> text. Decodes the word and sentence clips and writes
    report.txt showing which sounds the lip reader gets right for this person."""
    import re
    d = profile_dir(user)
    index = os.path.join(d, "clips.tsv")
    if not os.path.exists(index):
        return "No clips recorded yet."
    rows = [l.rstrip("\n").split("\t") for l in open(index, encoding="utf-8") if l.strip()]
    norm = lambda s: re.sub(r"[^a-z' ]+", " ", s.lower()).split()
    by_sound = {}
    for name, path, ipa, step, text in rows:
        if step == "sound" or not os.path.exists(path):
            continue
        try:
            hyp = transcribe(path)
        except Exception:
            hyp = ""
        ref, got = norm(text), norm(hyp)
        if step == "word":
            score = 1.0 if ref and ref[0] in got else 0.0
        else:
            score = sum(1 for w in ref if w in got) / max(len(ref), 1)
        by_sound.setdefault(ipa, {})[step] = (score, hyp)

    lines, good, weak = [], [], []
    lines.append(f"Lip-reading report for {user}  ({time.strftime('%Y-%m-%d %H:%M')})")
    lines.append("score = share of words the lip reader got right (word clip + sentence clip)\n")
    for ipa, word, sentence, vis, _ in SOUNDS:
        r = by_sound.get(ipa)
        if not r:
            lines.append(f"/{ipa:3s}/ {word:9s} not recorded")
            continue
        scores = [v[0] for v in r.values()]
        score = sum(scores) / len(scores)
        note = "  (hard to see for everyone)" if vis == "hard" else ""
        lines.append(f"/{ipa:3s}/ {word:9s} {score:4.0%}  heard: {r.get('sentence', ('', '-'))[1].lower()}{note}")
        (good if score >= 0.6 else weak).append((ipa, word, vis))
    lines.append("")
    lines.append("Read well:   " + ", ".join(f"/{i}/ ({w})" for i, w, _ in good))
    lines.append("Read poorly: " + ", ".join(f"/{i}/ ({w})" + ("*" if v == "hard" else "") for i, w, v in weak))
    lines.append("* = made at the back of the mouth, hard to see for every speaker")
    lines.append("\nTip: tune the model on these recordings with:")
    lines.append(f"  python tools/personalize.py auto \"{os.path.join(d, 'manifest.tsv')}\" \"{os.path.join(d, 'model.pth')}\"")
    text = "\n".join(lines)
    open(os.path.join(d, "report.txt"), "w", encoding="utf-8").write(text)
    return text
