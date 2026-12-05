"""The app's reading path end to end, without a camera or keyboard: frames go to LiveFaces
as the camera loop sends them, the worker reads and "types" (pynput stubbed, typed text
printed). Checks it runs and shows where the time goes.

  python tools/bench/worker_check.py [--user angA_0_0] [clip.mp4 ...]
  python tools/bench/worker_check.py --spell [--word grid] [--speaker s01] [--spell-weights model.pth]

Default clips: 4 of person A's test clips straight on and 1 turned 45 deg (the turn check
must still turn it back), the last one also read again as an F10 take.
--spell: F7, the letters of --word (GRID letter clips, data/bench/letters, test split),
the last letter again with F10 (another recording of it), F7.
"""
import os
import sys
import time
import types

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)
os.chdir(ROOT)

typed = []


class _Keyboard:
    def type(self, s):
        typed.append(s)

    def tap(self, k):
        typed.append("<bs>")


class _HotKeys:
    def __init__(self, keys):
        pass

    def start(self):
        pass


kb = types.ModuleType("pynput.keyboard")
kb.Controller, kb.GlobalHotKeys, kb.Key = _Keyboard, _HotKeys, types.SimpleNamespace(backspace="bs")
kb.Listener = _HotKeys
sys.modules["pynput"] = types.ModuleType("pynput")
sys.modules["pynput"].keyboard = kb
sys.modules["pynput.keyboard"] = kb

import lipread_app as APP  # noqa: E402
import recognizer as R  # noqa: E402
import turn_face as T  # noqa: E402

user = sys.argv[sys.argv.index("--user") + 1] if "--user" in sys.argv else "angA_0_0"
clips = [a for a in sys.argv[1:] if a.endswith(".mp4")] or (
    [f"data/bench/angle_clips/A_0_0/p1_00{k}.mp4" for k in (1, 2, 3, 4)] + ["data/bench/angle_clips/A_45_0/p1_005.mp4"])


def run(self):
    for i, c in enumerate(clips + clips[-1:]):
        again = i == len(clips)
        frames = T.read_app_frames(c)
        t0 = time.time()
        stamped, keys = [], []
        for k, f in enumerate(frames):  # as the camera loop: one frame every 1/25 s
            stamped.append((t0 + k / 25.0, f))
            keys.append(self.faces.add(f))
            time.sleep(1 / 25.0)
        self.again_take = again
        self.busy += 1
        self.jobs.put((stamped, keys, again))
        while self.busy:
            time.sleep(0.02)
        print(f"  {os.path.basename(os.path.dirname(c))}/{os.path.basename(c)}{' (F10)' if again else ''}: "
              f"turn {self.rec.last_yaw if hasattr(self.rec, 'last_yaw') else None}", flush=True)


def run_spell(self):
    word = sys.argv[sys.argv.index("--word") + 1] if "--word" in sys.argv else "grid"
    spk = sys.argv[sys.argv.index("--speaker") + 1] if "--speaker" in sys.argv else "s01"
    rows = [l.split("\t") for l in open("data/bench/letters/index.tsv") if l.split("\t")[0] == spk]
    pick = {}
    for r in rows:
        if r[5].strip() == "test":
            pick.setdefault(r[2], []).append(f"data/bench/letters/0_0/{spk}/{r[1]}.mp4")
    for r in (self.rec, self.rec.spell_reader):
        if getattr(r, "_spell_thread", None):
            r._spell_thread.join()  # the magnet correction / own examples, ready as in normal use
    self.toggle_spell()
    seq = [(pick[ch][0], False) for ch in word] + [(pick[word[-1]][1], True)]
    for path, again in seq:
        frames = T.read_app_frames(path)
        t0 = time.time()
        stamped, keys = [], []
        for k, f in enumerate(frames):
            stamped.append((t0 + k / 25.0, f))
            keys.append(self.faces.add(f))
            time.sleep(1 / 25.0)
        self.busy += 1
        self.jobs.put(("spell", (stamped, keys), again))
        while self.busy:
            time.sleep(0.02)
    self.toggle_spell()
    while self.busy:
        time.sleep(0.02)


APP.App.run = run_spell if "--spell" in sys.argv else run
extra = ["--spell-weights", sys.argv[sys.argv.index("--spell-weights") + 1]] if "--spell-weights" in sys.argv else []
sys.argv = [sys.argv[0], "--user", user, "--no-daily", "--no-learn", "--skip-setup"] + extra
APP.main()
print("typed:", "".join(typed).replace("<bs>", "⌫"))
