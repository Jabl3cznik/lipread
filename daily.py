"""Learn from daily use: keep the clips the app read well, to tune the model on later.

Every dictation clip is kept with its final text (after any F10 take or F8 letters) in
data/profiles/<user>/daily/ - unless it was a single take the app was unsure about
(confidence below UNSURE), since half of those are wrong. `tools/personalize.py daily
<user>` then tunes the model on the setup recordings plus these clips.

In tests (person A, tools/bench/daily_learn.py) adding 39 such clips to the setup
recordings took one take from 12.2% to 10.2% words wrong, F10 3.9% -> 3.9%, list words
69% -> 70% (README, "Learning from daily use").
"""
import os
import shutil
import time

MAX_CLIPS = 400     # the oldest are dropped beyond this (about 1 MB each)
HINT_EVERY = 30     # new clips before the app suggests tuning again


def folder(user):
    import enrollment
    return os.path.join(enrollment.profile_dir(user), "daily")


def rows(user):
    """[(clip id, path, text, how)] of the kept clips, oldest first."""
    p = os.path.join(folder(user), "daily.tsv")
    if not os.path.exists(p):
        return []
    with open(p, encoding="utf-8") as manifest:
        return [tuple(line.rstrip("\n").split("\t")[:4]) for line in manifest if line.strip()]


def mark_tuned(user):
    """Called after tuning: the clips kept so far are in the model."""
    with open(os.path.join(folder(user), "tuned.txt"), "w") as f:
        f.write(str(len(rows(user))))


def new_since_tuning(user):
    p = os.path.join(folder(user), "tuned.txt")
    done = int(open(p).read().strip() or 0) if os.path.exists(p) else 0
    return max(0, len(rows(user)) - done)


class DailyClips:
    """The clips of the utterance being dictated stay pending until the next one starts
    (an F10 take or F8 letters can still change its text); then they are kept or dropped."""

    def __init__(self, user, unsure):
        self.user, self.unsure = user, unsure
        self.dir = folder(user)
        os.makedirs(self.dir, exist_ok=True)
        self.tsv = os.path.join(self.dir, "daily.tsv")
        self.pending = None
        self.hinted = False

    def _move(self, path):
        dst = os.path.join(self.dir, f"{time.strftime('%Y%m%d_%H%M%S')}_{int(time.time() * 1000) % 1000:03d}.mp4")
        shutil.move(path, dst)
        return dst

    def reading(self, path, text, confidence, again=False):
        """A clip was read (`again`: another take of the pending utterance). Returns the
        number of clips kept since the last tuning."""
        if again and self.pending:
            self.pending["clips"].append(self._move(path))
            self.pending.update(text=text, how="f10")
            return new_since_tuning(self.user)
        kept = self.finish()
        self.pending = {"clips": [self._move(path)], "text": text,
                        "how": "sure" if confidence is not None else "book"}
        if confidence is not None and confidence < self.unsure:
            self.pending["how"] = "unsure"
        return kept

    def reviewed(self, path, text):
        """Keep only the final take and the wording explicitly accepted by the user."""
        self.reading(path, text, None)
        self.pending["how"] = "reviewed"
        return self.finish()

    def letters(self, text):
        """The pending utterance was read again with the first letters (F8)."""
        if self.pending:
            self.pending.update(text=text, how="letters")

    def finish(self):
        """Keep or drop the pending clips; returns the number of clips kept since the last tuning."""
        p, self.pending = self.pending, None
        if not p:
            return new_since_tuning(self.user)
        if not p["text"] or p["how"] == "unsure":
            for c in p["clips"]:
                if os.path.exists(c):
                    os.remove(c)
            return new_since_tuning(self.user)
        with open(self.tsv, "a", encoding="utf-8") as f:
            for c in p["clips"]:
                cid = os.path.splitext(os.path.basename(c))[0]
                f.write(f"{cid}\t{c}\t{p['text']}\t{p['how']}\n")
        self._trim()
        return new_since_tuning(self.user)

    def _trim(self):
        r = rows(self.user)
        if len(r) <= MAX_CLIPS:
            return
        for _, path, _, _ in r[:-MAX_CLIPS]:
            if os.path.exists(path):
                os.remove(path)
        with open(self.tsv, "w", encoding="utf-8") as f:
            for row in r[-MAX_CLIPS:]:
                f.write("\t".join(row) + "\n")
        p = os.path.join(self.dir, "tuned.txt")
        if os.path.exists(p):  # the dropped clips no longer count as tuned
            done = int(open(p).read().strip() or 0)
            open(p, "w").write(str(max(0, done - (len(r) - MAX_CLIPS))))
