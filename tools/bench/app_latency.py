"""Key press to typed text through the whole app, without a camera or keyboard.

  python tools/bench/app_latency.py [--n 20] [--again] [--pause S] [--check] [app options, e.g. --no-live-crop]

The app's own App runs (pynput stubbed): F9, the clip's frames go in at 25 fps exactly as
the camera loop sends them (App.frames, LiveFaces, live_reader), F9 again; the time from the
second F9 to the typed text is measured. --again: each clip is then read again as an F10
take (the next clip of the same sentence, when there is one). Clips: the turbo.py test clips
(data/bench/turbo_clips.json). Results go to data/bench/app_latency_<tag>.json, tag from
LAT_TAG (default: the options). --pause S: S seconds of keeping still before the key
press. --check: compare the live encoder output with the same
frames cropped and encoded at once.
"""
import json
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

from lipread import app as APP  # noqa: E402
import turn_face as T  # noqa: E402
from lib import norm, edit_distance  # noqa: E402

N = int(sys.argv[sys.argv.index("--n") + 1]) if "--n" in sys.argv else 20
PAUSE = float(sys.argv[sys.argv.index("--pause") + 1]) if "--pause" in sys.argv else 0.0
AGAIN = "--again" in sys.argv
app_opts = [a for i, a in enumerate(sys.argv[1:], 1)
            if a not in ("--again", "--n", "--pause") and sys.argv[i - 1] not in ("--n", "--pause")]
TAG = os.environ.get("LAT_TAG") or ("_".join(o.strip("-") for o in app_opts) or "default")
DS = "data/hf_webcam"


def with_pause(frames):
    """--pause S: the person stays still for S seconds before pressing the key (the last
    frame again, with a little camera noise)."""
    if not PAUSE:
        return frames
    import numpy as np
    rng = np.random.default_rng(0)
    last = frames[-1].astype(np.int16)
    still = [np.clip(last + rng.normal(0, 2, last.shape), 0, 255).astype(np.uint8) for _ in range(int(PAUSE * 25))]
    return list(frames) + still


def record(self, frames):
    """F9, frames at 25 fps as the camera loop adds them, F9; seconds until typed."""
    frames = with_pause(frames)
    self.toggle()
    t0 = time.time()
    for k, f in enumerate(frames):
        now = t0 + k / 25.0
        while time.time() < now:
            time.sleep(0.002)
        self.frames.append((now, f))
        if self.faces:
            self.frame_keys.append(self.faces.add(f))
            if self.live:
                self.live.add(now, f, self.frame_keys[-1])
    n0 = len(typed)
    self.toggle()
    t1 = time.time()
    while self.busy:
        time.sleep(0.005)
    return time.time() - t1, "".join(t for t in typed[n0:] if t != "<bs>").strip()


def run(self):
    cl = json.load(open("data/bench/turbo_clips.json"))
    clips = cl["one"][:N]
    partner = {a: b for a, b in cl["pairs"]}
    out = []
    record(self, T.read_app_frames(os.path.join(DS, clips[0] + ".mkv")))  # warm-up
    for c in clips:
        frames = T.read_app_frames(os.path.join(DS, c + ".mkv"))
        sec, text = record(self, frames)
        row = {"clip": c, "seconds": sec, "text": text, "ref": open(os.path.join(DS, c + ".txt")).read().strip()}
        if AGAIN:
            self.again_take = True  # F10 (App.toggle_again): the next recording is another take
            other = partner.get(c, c)
            sec2, text2 = record(self, T.read_app_frames(os.path.join(DS, other + ".mkv")))
            row.update(again_seconds=sec2, again_text=text2)
        out.append(row)
        print(f"  {c}: {sec:.2f} s  {text}" + (f"   | F10 {row['again_seconds']:.2f} s" if AGAIN else ""), flush=True)
    e = sum(edit_distance(norm(r["ref"]), norm(r["text"])) for r in out)
    n = sum(len(norm(r["ref"])) for r in out)
    avg = sum(r["seconds"] for r in out) / len(out)
    print(f"{TAG}: {len(out)} clips, key release to typed text {avg:.2f} s on average, words wrong {100 * e / n:.1f}%"
          + (f", F10 {sum(r['again_seconds'] for r in out) / len(out):.2f} s" if AGAIN else ""))
    json.dump(out, open(f"data/bench/app_latency_{TAG}.json", "w"), indent=1)
    os._exit(0)


diffs = []
if "--check" in sys.argv:  # live encoder output vs the same frames cropped and encoded at once
    app_opts.remove("--check")
    from lipread import live_reader as LR
    _finish = LR.LiveEncoder.finish

    def finish(self, s, picked, landmarks, n_frames):
        enc = _finish(self, s, picked, landmarks, n_frames)
        if enc is not None:
            x = LR.to_input(self.rec, LR.crops_of(self.rec, [s.grays[i] for i in picked], landmarks))
            diffs.append(float((enc - self.rec.encode_video(x)).abs().max()))
            print(f"    live vs at once: largest encoder difference {diffs[-1]:.2e}")
        else:
            print(f"    live encoder not used ({s.failed if s else 'no recording'})")
        return enc
    LR.LiveEncoder.finish = finish

APP.App.run = run
sys.argv = [sys.argv[0], "--user", "bench_latency", "--no-daily", "--no-learn", "--skip-setup"] + app_opts
APP.main()
