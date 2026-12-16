"""Silent dictation from lip movements.

Press the hotkey (F9 by default), mouth a sentence, press it again.
The text is typed wherever your cursor is. Not right? Press F10, mouth the SAME
thing again, press F10: both takes are read together and the typed text is
replaced (2 takes: 10.2% -> 7.1% words wrong in tests, 3 takes: 14.0% -> 4.6%).

Based on Chaplin (https://github.com/amanvirparhar/chaplin, MIT license),
with these changes:
  * records at the full camera resolution instead of 213x160 pixels,
    and without heavy JPEG compression
  * re-times every recording to exactly 25 frames per second, the rate the
    model was trained on (Chaplin recorded 16 fps and fed it in as if it were 25)
  * shows a live lighting / distance / angle check before you record
  * the AI text cleanup (Ollama) is optional and off by default: in tests on
    100 sentences it changed accuracy by only 0.2 points and sometimes deleted
    correct words; split compound words ("some one") are joined by a rule instead
  * default hotkey is F9, because pressing Alt alone opens the menu bar in
    many Windows programs (e.g. Notepad) and the typed text then goes to the menu
"""
from contextlib import ExitStack
import os
import queue
import sys
import tempfile
import threading
import time

import cv2
import numpy as np

from app_config import build_parser
from review import Draft
from recording import MIN_SECONDS, MODEL_FPS, retime_to_fps, write_clip
from reader_setup import make_recognizer, build_library
from text_output import Cleanup, tidy

HERE = os.path.dirname(os.path.abspath(__file__))


# ----------------------------------------------------------------------------
# Live camera check
# ----------------------------------------------------------------------------
class FaceCheck:
    """Cheap live check of lighting, distance and head angle (camera position).

    Called on every 5th camera frame. The angle and distance are judged on the median
    of the last WINDOW checks (about 2 s), so the message does not flicker while the
    mouth moves. The angle is checked before the distance: a face turned away looks
    narrower, and "Move closer" would be the wrong advice.

    Thresholds come from straight-on recordings turned to other angles
    (tools/bench/angle_sweep.py, tools/bench/check_calib.py; README "Facing the camera from an angle"):
      turn = |nose x - eye middle x| / eye distance: 0.05 straight on, 0.17 with the
             camera 15 deg to the side, 0.28 at 30, 0.40 at 45. Words wrong (one take):
             16% straight on, 15% at 15, 23% at 30, 56% at 45 (35% turned back).
      tilt = (mouth y - nose y) / (nose y - eye y): 1.09 straight on, 1.46 with the
             camera 20 deg below, 0.82 with it 20 deg above (corrected for the turn,
             see measure()); single clips straight on: 0.97-1.35. Words wrong with the
             camera 20 deg below / above: 25% / 30%, and 47% at 35 deg below.
    """

    WINDOW = 10
    TURN_MAX = 0.25
    TILT_LOW_CAMERA = 1.40    # camera below the face (laptop on the lap, phone held low)
    TILT_HIGH_CAMERA = 0.85   # camera above the face
    MIN_WIDTH = 0.20

    def __init__(self):
        import collections
        import mediapipe as mp
        self.det = mp.solutions.face_detection.FaceDetection(
            model_selection=0, min_detection_confidence=0.5)
        self.recent = collections.deque(maxlen=self.WINDOW)

    def reset(self):
        self.recent.clear()

    def measure(self, bgr):
        """(turn, tilt, box width, face light) of one frame, or None without a face."""
        h, w = bgr.shape[:2]
        res = self.det.process(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        if not res.detections:
            return None
        d = res.detections[0].location_data
        box = d.relative_bounding_box
        x0, y0 = max(int(box.xmin * w), 0), max(int(box.ymin * h), 0)
        x1, y1 = min(int((box.xmin + box.width) * w), w), min(int((box.ymin + box.height) * h), h)
        face = bgr[y0:y1, x0:x1]
        light = float(cv2.cvtColor(face, cv2.COLOR_BGR2GRAY).mean()) if face.size else -1.0
        kp = d.relative_keypoints  # 0 right eye, 1 left eye, 2 nose tip, 3 mouth
        eye_mid_x, eye_y = (kp[0].x + kp[1].x) / 2, (kp[0].y + kp[1].y) / 2
        turn = abs(kp[2].x - eye_mid_x) / (abs(kp[0].x - kp[1].x) or 1e-6)
        tilt = (kp[3].y - kp[2].y) / ((kp[2].y - eye_y) or 1e-6)
        # a turned face also lowers the tilt (0.90 instead of 1.1 at 25 deg to the side,
        # with the camera at eye level); without this the camera looked "too high"
        tilt /= 1 - 0.5 * min(turn, 0.6)
        return turn, tilt, box.width, light

    def __call__(self, bgr):
        m = self.measure(bgr)
        if m is None:
            self.recent.clear()
            return False, "No face found - look at the camera"
        if m[3] < 0:
            return False, "Move into the middle of the picture"
        self.recent.append(m)
        turn, tilt, width, light = np.median(np.array(self.recent), axis=0)
        if turn > self.TURN_MAX:
            return False, "Turn your face straight to the camera"
        if tilt > self.TILT_LOW_CAMERA:
            return False, "Camera too low - raise it to eye level"
        if tilt < self.TILT_HIGH_CAMERA:
            return False, "Camera too high - lower it to eye level"
        if width < self.MIN_WIDTH:
            return False, "Move closer to the camera"
        if light < 70:
            return False, "Too dark - put a light in front of you"
        if light > 215:
            return False, "Too bright - reduce the light on your face"
        return True, "Ready"


class LiveFaces:
    """Finds the face points of each frame while the person is still recording, in a
    background thread, so the reader does not have to after the key is pressed (about
    1.5-2 s of a 6 s reading). Same detector and settings as the reader's own
    (pipelines/detectors/mediapipe), on the same gray pixels that are written to the clip.
    Every MESH_EVERY-th frame also gets the face mesh, which tells how far the face is
    turned (the reader's turn check, recognizer.to_front, does the same on the clip)."""

    MESH_EVERY = 5

    def __init__(self):
        from pipelines.detectors.mediapipe.detector import LandmarksDetector
        self.det = LandmarksDetector()
        self.mesh = None  # made in the thread (face_turn.new_face_mesh)
        self.q = queue.Queue()
        self.found = {}
        self.meshes = {}
        self.n = 0
        self.lock = threading.Lock()
        threading.Thread(target=self._run, daemon=True).start()

    def add(self, gray):
        """Queue one recorded frame; returns its key."""
        self.n += 1
        self.q.put((self.n, gray))
        return self.n

    def _run(self):
        import face_turn
        while True:
            key, gray = self.q.get()
            rgb = mesh = None
            try:
                rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
                lm = self.det.detect([rgb], self.det.full_range_detector)[0]
            except Exception:
                lm = None
            if key % self.MESH_EVERY == 0 and rgb is not None:
                try:
                    self.mesh = self.mesh or face_turn.new_face_mesh()
                    mesh = face_turn.landmarks([gray], self.mesh)[0]
                except Exception:
                    mesh = None
            with self.lock:
                self.found[key] = lm
                if key % self.MESH_EVERY == 0:
                    self.meshes[key] = mesh
            self.q.task_done()

    def take(self, keys, timeout=5.0):
        """(face points for these frames, turn angle) - waits for the last ones. Points
        None: let the reader find them itself (not finished in time, or no face in any
        frame); angle None: let the reader measure it."""
        end = time.time() + timeout
        while time.time() < end:
            with self.lock:
                if all(k in self.found for k in keys):
                    break
            time.sleep(0.01)
        import recognizer
        with self.lock:
            out = [self.found.get(k, "missing") for k in keys]
            meshes = [self.meshes[k] for k in sorted(set(keys)) if k in self.meshes]
            last = max(keys, default=0)
            for d in (self.found, self.meshes):
                for k in list(d):
                    if k <= last:
                        del d[k]
        yaw = recognizer.turn_angle(meshes) if meshes else None
        if any(isinstance(o, str) for o in out) or all(o is None for o in out):
            return None, yaw
        return out, yaw


# ----------------------------------------------------------------------------
# Camera overlay
# ----------------------------------------------------------------------------
_FONT_CACHE = {}
FONT_FILES = [
    r"C:\Windows\Fonts\segoeui.ttf", r"C:\Windows\Fonts\arial.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/System/Library/Fonts/Supplemental/Arial Unicode.ttf", "/Library/Fonts/Arial Unicode.ttf",
]


def _font(size):
    if size not in _FONT_CACHE:
        from PIL import ImageFont
        font = None
        for f in FONT_FILES:
            if os.path.exists(f):
                font = ImageFont.truetype(f, size)
                break
        _FONT_CACHE[size] = font
    return _FONT_CACHE[size]


def draw_panel(view, lines):
    """Draw lines of text (with IPA symbols such as ʃ θ ŋ) on a dark panel at
    the bottom of the image. lines: list of (text, scale)."""
    from PIL import Image, ImageDraw
    w = view.shape[1]
    font_of = lambda s: _font(int(32 * s))
    if font_of(1.0) is None:  # no TrueType font: plain OpenCV text without IPA
        y = view.shape[0] - 25 * len(lines)
        for text, s in lines:
            cv2.putText(view, text.encode("ascii", "replace").decode(), (10, y),
                        cv2.FONT_HERSHEY_SIMPLEX, s * 0.8, (255, 255, 255), 1)
            y += 25
        return view
    measure = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    wrapped = []
    for text, s in lines:
        f, line = font_of(s), ""
        for word in text.split(" "):
            test = (line + " " + word).strip()
            if measure.textlength(test, font=f) > w - 20 and line:
                wrapped.append((line, f)); line = word
            else:
                line = test
        wrapped.append((line, f))
    heights = [f.size + 6 for _, f in wrapped]
    top = view.shape[0] - sum(heights) - 10
    img = Image.fromarray(cv2.cvtColor(view, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(img, "RGBA")
    d.rectangle([0, top - 6, w, view.shape[0]], fill=(0, 0, 0, 190))
    y = top
    for (line, f), h in zip(wrapped, heights):
        d.text((10, y), line, font=f, fill=(255, 255, 255))
        y += h
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)


def enhance(gray):
    """Contrast boost for dim rooms (CLAHE on brightness)."""
    return cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)


CONTEXT_WITHOUT_LISTEN = False  # (tools/bench/worker_check.py --context feeds the other person's lines itself)


def setup_context(args, rec):
    """--listen: the other person's last line (microphone, local Whisper), with --topic,
    re-ranks the lip reader's best free guesses with a local text model (context.py). Without
    --listen nothing is loaded: your own sentences and the topic alone gave no gain (README,
    "Context: what was said before"). Returns (Context, Listener), or (None, None)."""
    if args.list or args.record or getattr(args, "no_context", False):
        return None, None
    if not args.listen and not CONTEXT_WITHOUT_LISTEN:
        if getattr(args, "topic", None):
            print("--topic is used only together with --listen (alone it did not help pick the words).")
        return None, None
    import context as CX
    ctx = CX.Context(topic=getattr(args, "topic", None) if CX.USE_TOPIC else None,
                     own=CX.USE_OWN, partner_lines=CX.PARTNER_LINES)
    listener = None
    if args.listen:
        import listen
        try:
            listener = listen.Listener(lambda t: ctx.add(CX.PARTNER, t), model=args.listen_model).start()
            print("Listening: what the other person says is written down (never saved) and used as context.")
        except (ImportError, OSError) as e:
            print(f"--listen is not available ({e}). {listen.install_hint()}")
            if not CONTEXT_WITHOUT_LISTEN:
                return None, None  # nothing to listen to: do not load the text model
    model = args.context_model or CX.MODEL
    int8 = CX.use_int8(getattr(args, "context_full_precision", False), getattr(args, "context_int8", False))
    scorer = CX.Scorer(model, int8=int8, background=True)
    rec.set_context(ctx, scorer, CX.WEIGHT, CX.WORDS, top=CX.TOP)
    print(f"Context: what the other person says helps pick your words ({model}{', 8-bit' if int8 else ''}, "
          f"loading in the background)")
    return ctx, listener


# ----------------------------------------------------------------------------
# App
# ----------------------------------------------------------------------------
class App:
    def __init__(self, args):
        from pynput import keyboard

        self.args = args
        print("Loading lip-reading model ...")
        self.rec = make_recognizer(args)
        import enrollment
        self.enroll = None
        if not args.record and (args.setup or (enrollment.status(args.user) == "new" and not args.skip_setup)):
            self.enroll = enrollment.Enrollment(args.user)
        self.message, self.message_until = "", 0
        self.cleanup = Cleanup(args.cleanup_model if args.cleanup else None)
        # recording mode: collect training clips for tools/personalize.py
        self.sentences = []
        if args.record:
            self.sentences = [l.strip() for l in open(args.record, encoding="utf-8") if l.strip()]
            self.rec_dir = os.path.abspath(os.path.join("data", "my_recordings"))
            os.makedirs(self.rec_dir, exist_ok=True)
            self.manifest = os.path.join(self.rec_dir, "manifest.tsv")
            done = 0
            if os.path.exists(self.manifest):
                done = sum(1 for l in open(self.manifest, encoding="utf-8") if l.strip())
            self.rec_index = done
        self.check = FaceCheck()
        self.keyboard = keyboard.Controller()
        self.recording = False
        self.again_take = False   # the current recording is another take of the last utterance
        self.last_typed = ""      # what was typed for the last utterance (replaced after an F10 take)
        self.learned_new = None   # a text first learned from the last reading (dropped if F10 follows)
        self.frames, self.frame_keys = [], []
        self.faces = None if getattr(args, "no_live_faces", False) else LiveFaces()
        # mouth crop and visual front-end while recording (live_reader.py); needs LiveFaces
        self.live = None
        if self.faces and not getattr(args, "no_live_crop", False) and not self.rec.mirror:
            import live_reader
            self.live = live_reader.LiveEncoder(self.rec, self.faces)
        self.jobs = queue.Queue()
        self.busy = 0
        self.worker = threading.Thread(target=self._worker, daemon=True)
        self.draft = None
        keys = {args.hotkey: self.toggle}
        listener_options = {}
        if args.review and os.name == "nt":
            self.review_keys_down = set()
            listener_options["win32_event_filter"] = self._review_key
        elif args.review:
            keys.update({"<f4>": self.next_choice, "<f5>": self.discard, "<f6>": self.accept})
        if args.again_key and not args.record:
            keys[args.again_key] = self.toggle_again
        # F8: type the first letter of each word as a hint for the last reading
        self.letters, self.letters_typed, self.letter_listener = None, 0, None
        # learn from daily use: well-read clips are kept to tune on later (daily.py)
        self.daily = None
        if not args.record and not args.list and getattr(args, "daily", False):
            import daily
            from recognizer import UNSURE
            self.daily = daily.DailyClips(args.user, UNSURE)
        if not args.review and getattr(args, "letters_key", None) and not args.record and not args.list:
            keys[args.letters_key] = self.toggle_letters
        # F7: spelling - one letter per recording, typed with no space (spelling.txt)
        self.spelling, self.spelled, self.last_spelled = False, "", ""
        if not args.review and getattr(args, "spell_key", None) and not args.record and not args.list and self.rec.spelling:
            keys[args.spell_key] = self.toggle_spell
        self.hotkey = keyboard.GlobalHotKeys(keys, **listener_options)
        self.context, self.listener = setup_context(args, self.rec)

    def say(self, text, seconds=2.5):
        print(text)
        self.message, self.message_until = text, time.time() + seconds

    def _review_key(self, msg, data):
        # Plain F5 refreshes a browser and F6 can move focus to its address bar.
        # Consume just the review keystrokes, including repeats and key-up.
        key = data.vkCode
        if key not in (0x73, 0x74, 0x75) or data.flags & 0x10:  # injected
            return
        if key in self.review_keys_down:
            if msg in (0x101, 0x105):  # WM_KEYUP, WM_SYSKEYUP
                self.review_keys_down.remove(key)
            self.hotkey.suppress_event()
            return
        if msg != 0x100 or not self.draft:  # WM_KEYDOWN
            return
        import ctypes
        if any(ctypes.windll.user32.GetAsyncKeyState(k) & 0x8000
               for k in (0x10, 0x11, 0x12, 0x5B, 0x5C)):  # Shift, Ctrl, Alt, Win
            return
        self.review_keys_down.add(key)
        (self.next_choice, self.discard, self.accept)[key - 0x73]()
        self.hotkey.suppress_event()

    def next_choice(self):
        if self.draft and not self.busy and not self.recording:
            self.draft = self.draft.next()

    def discard(self):
        if self.draft and not self.busy and not self.recording:
            self.busy += 1
            draft, self.draft = self.draft, None
            self.jobs.put(("discard", draft, None))

    def accept(self):
        if self.draft and not self.busy and not self.recording:
            self.busy += 1
            draft, self.draft = self.draft, None
            self.jobs.put(("accept", draft, None))

    def _resolve(self, action, draft):
        try:
            if action == "discard":
                self.say("Discarded. Ready for another take.")
                return
            text = draft.text
            self.keyboard.type(text + " ")
            self.say("Typed. Ready for another take.")
            if self.context:
                import context as CX
                self.context.add(CX.OWN, text)
            if self.args.learn:
                self.rec.learn(text)
            if draft.clip:
                self._daily_hint(self.daily.reviewed(draft.clip, text))
        finally:
            if draft.clip and os.path.exists(draft.clip):
                os.remove(draft.clip)

    def toggle_again(self):
        """F10: record another take of the last utterance (or stop that recording)."""
        if self.enroll:
            return
        if not self.recording:
            if self.args.review and self.busy:
                return
            previous = self.spelled if self.spelling else self.last_typed
            if not (self.draft if self.args.review else previous):
                self.say("Nothing to repeat yet - use F9 first.")
                return
            self.again_take = True
        self.toggle()

    def toggle_spell(self):
        """F7: spelling on / off. While on, each F9 recording is one letter - mouth its name
        (bee) or its spelling word (bravo; these look clearly different on the lips) - typed
        with no space; F10 reads the last letter again with both takes and replaces it.
        F7 again ends the word with a space."""
        if self.enroll or self.recording:
            return
        key = self.args.spell_key.strip("<>").upper()
        if not self.spelling:
            self.spelling, self.spelled, self.last_spelled = True, "", ""
            self.say(f"SPELLING: one letter per {self.args.hotkey.strip('<>').upper()} "
                     f"(say it, or alpha, bravo...). {key} to finish.", 5)
            return
        self.spelling = False
        self.busy += 1
        self.jobs.put(("spell_end", None, None))

    def toggle_letters(self):
        """F8, the first letters of the words, F8: the last utterance is read again with only
        sentences whose words start with these letters (all 238 webcam clips: 31.9% -> 11.1%
        words wrong). The letters land in your document while you type; they are removed."""
        name = self.args.letters_key.strip("<>").upper()
        if self.enroll:
            return
        if self.letters is None:
            if not self.last_typed or not self.rec.takes:
                self.say(f"Nothing to correct yet - use {self.args.hotkey.strip('<>').upper()} first.")
                return
            self.letters, self.letters_typed = "", 0
            from pynput import keyboard
            self.letter_listener = keyboard.Listener(on_press=self._letter_key)
            self.letter_listener.start()
            self.say(f"Type the first letter of each word, then press {name}", 8)
            return
        self.letter_listener.stop()
        typed = self.letters_typed
        letters = "".join(c for c in self.letters if c.isalpha() or c == "?")
        self.letters = None
        if not any(c.isalpha() or c == "?" for c in letters):
            self.say("No letters typed - nothing changed.")
            self._remove(typed)
            return
        self.busy += 1
        self.jobs.put(("letters", letters, typed))

    def _letter_key(self, key):
        """Collects what is typed after F8 exactly as it lands in the document."""
        if self.letters is None:
            return
        from pynput import keyboard
        ch = getattr(key, "char", None)
        if ch:
            self.letters += ch
        elif key == keyboard.Key.space:
            self.letters += " "
        elif key == keyboard.Key.backspace:
            self.letters = self.letters[:-1]
        self.letters_typed = len(self.letters)

    def _read_spelled(self, frames, keys, again, path):
        picked = retime_to_fps([(t, i) for i, (t, _) in enumerate(frames)])
        write_clip([frames[i][1] for i in picked], path)
        t = time.time()
        lms, yaw = (self.faces.take([keys[i] for i in picked]) if self.faces and len(keys) == len(frames)
                    else (None, None))
        again = again and bool(self.last_spelled)
        name = self.rec.spell(path, again=again, landmarks=lms, yaw=yaw)
        os.remove(path)
        if not name or not name.strip():
            self.say("No letter detected. Try again.")
            return
        if again:  # replace the last letter
            self._remove(len(self.last_spelled))
            self.spelled = self.spelled[:-len(self.last_spelled)]
        case = getattr(self.args, "spell_case", "name")
        text = name.upper() if case == "upper" or (case == "name" and not self.spelled) else name.lower()
        self.keyboard.type(text)
        self.spelled += text
        self.last_spelled = text
        others = [a for a in self.rec.alternatives if a != name][:4]
        print(f"LETTER: {text}{'  [2+ takes]' if again else ''}   ({time.time() - t:.1f}s)"
              + (f"   other guesses: {' '.join(others)}" if others else ""))

    def _remove(self, n):
        from pynput.keyboard import Key
        for _ in range(n):
            self.keyboard.tap(Key.backspace)

    def _read_with_letters(self, letters, typed):
        t = time.time()
        raw = self.rec.with_letters(letters)
        if not raw:
            self.say("Could not read it with those letters.")
            self._remove(typed)
            return
        text = self.cleanup(raw)
        if not text.strip():
            self._remove(typed)
            self.say("No words detected. Try again.")
            return
        print(f"LETTERS: {letters.upper()}\nTYPED: {text}   ({time.time() - t:.1f}s)\n")
        self._remove(typed + len(self.last_typed))  # the letters, then the previous reading
        self.keyboard.type(text + " ")
        self.last_typed = text + " "
        if self.context:
            self.context.replace_last_own(text)
        if self.learned_new:
            self.rec.forget(self.learned_new)
        self.learned_new = text if self.rec.learn(text) else None
        if self.daily:
            self.daily.letters(text)

    def toggle(self):
        if self.args.review and not self.recording:
            if self.busy or (self.draft and not self.again_take):
                return
        if self.enroll and not self.enroll.started:
            self.enroll.start()  # F9 on the welcome screen begins the setup
            return
        if self.enroll and self.enroll.finished:
            return
        if not self.recording:
            self.frames, self.frame_keys = [], []
            if self.live and not self.enroll and not self.sentences and not self.spelling:
                self.live.start()
            self.recording = True
        elif self.enroll:
            self.recording = False
            frames, self.frames = self.frames, []
            msg = self.enroll.save(frames, retime_to_fps, write_clip) if frames else "Too short - try again"
            if msg:
                self.say(msg)
            if self.enroll.finished:
                threading.Thread(target=self._finish_setup, daemon=True).start()
        else:
            self.recording = False
            frames, self.frames = self.frames, []
            keys, self.frame_keys = self.frame_keys, []
            if not frames or frames[-1][0] - frames[0][0] < MIN_SECONDS:
                print("Too short - mouth at least one full second.")
            elif self.sentences:
                self._save_training_clip(frames)
            elif self.spelling:
                self.busy += 1
                self.jobs.put(("spell", (frames, keys), self.again_take))
            else:
                self.busy += 1
                # the live crops of this recording go with it (the next one may start before
                # the reader gets to this one)
                live = self.live.stop() if self.live else None
                self.jobs.put((frames, (keys, live), self.again_take))
            self.again_take = False
            if self.live:
                self.live.stop()

    def _save_training_clip(self, frames):
        if self.rec_index >= len(self.sentences):
            return
        cid = f"me_{self.rec_index + 1:04d}"
        path = os.path.join(self.rec_dir, cid + ".mp4")
        write_clip(retime_to_fps(frames), path)
        with open(self.manifest, "a", encoding="utf-8") as f:
            f.write(f"{cid}\t{path}\t{self.sentences[self.rec_index]}\n")
        self.rec_index += 1
        print(f"Saved {self.rec_index}/{len(self.sentences)}")

    def _daily_hint(self, kept):
        import daily
        if kept >= daily.HINT_EVERY and not self.daily.hinted:
            self.daily.hinted = True
            msg = (f"{kept} well-read clips kept since the last tuning - to learn from them, close the app "
                   f"and run: tools\\personalize.py daily {self.args.user}")
            print(msg + "\n")
            self.say(f"{kept} new clips to learn from - see the console", 5)

    def _finish_setup(self):
        import enrollment
        print("\nSetup finished. Checking how well each sound is read (this takes a few minutes)...")
        report = enrollment.make_report(self.args.user, self.rec)
        print("\n" + report + "\n")
        build_library(self.args.user, self.rec)
        self.enroll = None
        self.say("Setup done - you can dictate now (report saved).", 5)

    def _worker(self):
        n = 0
        while True:
            job = self.jobs.get()
            if job is None:
                return
            frames, keys, again = job
            if frames in ("accept", "discard"):
                try:
                    self._resolve(frames, keys)
                except Exception as e:
                    self.say(f"Review failed. Check your document. {e}")
                finally:
                    self.busy -= 1
                continue
            if frames in ("spell", "spell_end"):
                try:
                    if frames == "spell":
                        n += 1
                        self._read_spelled(keys[0], keys[1], again, os.path.join(self.tmpdir, f"spell{n}.mp4"))
                    elif self.spelled:  # end of the spelled word
                        self.keyboard.type(" ")
                        print(f"SPELLED WORD: {self.spelled}\n")
                        self.last_typed, self.spelled, self.last_spelled = "", "", ""
                except Exception as e:
                    print(f"Could not read that letter: {e}")
                finally:
                    self.busy -= 1
                continue
            if frames == "letters":  # F8 hint: (letters, characters typed into the document)
                try:
                    self._read_with_letters(keys, again)
                except Exception as e:
                    print(f"Could not read it with those letters: {e}")
                finally:
                    self.busy -= 1
                continue
            n += 1
            path = os.path.join(self.tmpdir, f"clip{n}.mp4")
            try:
                keys, live = keys
                t = time.time()
                picked = retime_to_fps([(t, i) for i, (t, _) in enumerate(frames)])
                # face points found while recording (None: the reader finds them itself)
                # and how far the face is turned (None: the reader measures it itself)
                lms, yaw = (self.faces.take([keys[i] for i in picked]) if self.faces and len(keys) == len(frames)
                            else (None, None))
                # mouth crop and front-end done while recording: only when the reader would
                # not turn the face back to the front (it re-renders the clip for that)
                import recognizer as R
                enc = None
                if live and lms is not None and (
                        not self.rec.frontalize or (yaw is not None and abs(yaw) < R.FRONT_MIN_YAW - R.YAW_SKIP_MARGIN)):
                    enc = self.live.finish(live, picked, lms, len(frames))
                if enc is None:
                    write_clip([frames[i][1] for i in picked], path)
                if again and self.rec.takes:
                    raw, from_book = self.rec.again(path, landmarks=lms, yaw=yaw, enc=enc)
                else:
                    raw, from_book = self.rec.transcribe(path, landmarks=lms, yaw=yaw, enc=enc)
                text = raw if from_book else self.cleanup(raw)
                note = f"  [{self.rec.source}]" if from_book else ""
                takes = f"  [{len(self.rec.takes)} takes]" if again else ""
                if not text.strip():
                    self.say("No words detected. Try again.")
                    if not again:
                        self.last_typed = ""
                    continue
                label = "PREVIEW" if self.args.review else "TYPED"
                print(f"RAW: {raw}\n{label}: {text}{note}{takes}   ({time.time() - t:.1f}s)")
                from recognizer import UNSURE
                conf = getattr(self.rec, "confidence", None)
                unsure = conf is not None and conf < UNSURE and not from_book
                if self.args.review:
                    choices = [text]
                    for alternative in self.rec.alternatives:
                        option = alternative if self.args.list else tidy(alternative)
                        if alternative != raw and option.strip() and option not in choices:
                            choices.append(option)
                    if self.daily and not os.path.exists(path):
                        write_clip([frames[i][1] for i in picked], path)
                    if self.draft and self.draft.clip:
                        os.remove(self.draft.clip)
                    self.draft = Draft(tuple(choices), path if self.daily else None, unsure)
                    continue
                if unsure and self.args.again_key:
                    key = self.args.again_key.strip("<>").upper()
                    lk = (getattr(self.args, "letters_key", "") or "").strip("<>").upper()
                    self.say(f"Not sure ({conf:.0%}) - press {key} and mouth it again"
                             + (f", or {lk} and type the first letters" if lk else ""), 5)
                alts = [a for a in self.rec.alternatives if a != raw][:4]
                if alts:
                    print("  other guesses: " + " | ".join(alts))
                print()
                if again and self.last_typed:
                    from pynput.keyboard import Key
                    for _ in range(len(self.last_typed)):  # remove the previous reading
                        self.keyboard.tap(Key.backspace)
                    self.last_typed = ""
                if text:
                    self.keyboard.type(text + " ")
                    self.last_typed = text + " "
                    if self.context:  # what you said is context for what you say next
                        import context as CX
                        (self.context.replace_last_own(text) if again else self.context.add(CX.OWN, text))
                    # learned phrases: F10 means the last reading was wrong, so a text first
                    # learned from it is dropped; the new reading is remembered
                    if again and self.learned_new:
                        self.rec.forget(self.learned_new)
                    self.learned_new = text if self.rec.learn(text) else None
                if self.daily:
                    if not os.path.exists(path):  # read live: the clip is written after typing
                        write_clip([frames[i][1] for i in picked], path)
                    kept = self.daily.reading(path, text, None if from_book else conf, again=again)
                    self._daily_hint(kept)
            except Exception as e:
                self.say(f"Could not read that clip: {e}")
            finally:
                try:
                    if not (self.draft and self.draft.clip == path) and os.path.exists(path):
                        os.remove(path)
                except OSError as e:
                    print(f"Temporary clip cleanup failed: {e}")
                self.busy -= 1

    def run_session(self):
        with ExitStack() as stack:
            if self.listener:
                stack.callback(self.listener.stop)
            self.tmpdir = stack.enter_context(tempfile.TemporaryDirectory(prefix="lipread_"))
            self.worker.start()
            stack.callback(self._finish_jobs)
            self.run()

    def run(self):
        with ExitStack() as stack:
            self.hotkey.start()
            stack.callback(self.hotkey.stop)
            stack.callback(cv2.destroyAllWindows)
            cam = cv2.VideoCapture(self.args.camera, cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY)
            stack.callback(cam.release)
            self._camera_loop(cam)

    def _camera_loop(self, cam):
        cam.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cam.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        if not cam.isOpened():
            sys.exit("Could not open the camera. Close other apps using it (Zoom, Teams) and try again.")
        key_name = self.args.hotkey.strip("<>").upper()
        again_name = (self.args.again_key or "").strip("<>").upper()
        letters_name = "" if self.args.list else (getattr(self.args, "letters_key", "") or "").strip("<>").upper()
        if self.args.review:
            print(f"Ready. Use {key_name} to start and stop. F4 next guess, F5 discard, F6 type."
                  + (f" {again_name} to retry before typing." if again_name else ""))
            print("Focus the destination before pressing F6. Click the camera window and press Q to quit.")
        else:
            print(f"\nReady. Press {key_name} to start, mouth a sentence, press {key_name} again."
              + (f"\nWrong? Press {again_name}, mouth the same thing again, press {again_name}: "
                 "both takes are read together and the text is replaced." if again_name else "")
              + (f"\nStill wrong? Press {letters_name}, type the first letter of each word, press "
                 f"{letters_name}: it is read again with that hint." if letters_name else "")
              + "\nClick the camera window and press Q to quit.\n")
        last_frame = time.monotonic()
        ok, status, i = False, "", 0
        while True:
            got, frame = cam.read()
            if not got or frame is None:
                if time.monotonic() - last_frame >= 5:
                    sys.exit("Camera stopped responding. Reconnect it and restart Lipread.")
                if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q")):
                    break
                time.sleep(0.01)
                continue
            last_frame = time.monotonic()
            now = time.time()
            if i % 5 == 0:
                ok, status = self.check(frame)
            i += 1
            if self.recording:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                gray = enhance(gray) if self.args.enhance else gray
                self.frames.append((now, gray))
                if self.faces and not self.enroll and not self.sentences:
                    self.frame_keys.append(self.faces.add(gray))
                    if self.live:
                        self.live.add(now, gray, self.frame_keys[-1])

            view = cv2.flip(frame, 1)  # mirror only the preview, never the recording
            color = (0, 200, 0) if ok else (0, 140, 255)
            cv2.putText(view, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
            if self.sentences:
                if self.rec_index < len(self.sentences):
                    line = f"{self.rec_index + 1}/{len(self.sentences)}: {self.sentences[self.rec_index]}"
                else:
                    line = "All sentences recorded - press Q"
                cv2.rectangle(view, (0, view.shape[0] - 50), (view.shape[1], view.shape[0]), (0, 0, 0), -1)
                cv2.putText(view, line, (10, view.shape[0] - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            enroll = self.enroll
            draft = self.draft
            if enroll:
                panel = enroll.lines()
                if time.time() < self.message_until:
                    panel = [(self.message, 0.55)] + panel
                view = draw_panel(view, panel)
            elif draft and not self.recording and not self.busy:
                view = draw_panel(view, draft.panel(again_name))
            elif time.time() < self.message_until:
                view = draw_panel(view, [(self.message, 0.6)])
            heard = self.context.last_partner() if self.listener and self.context else None
            if heard and not draft and not self.spelling and not self.sentences:
                cv2.putText(view, f"THEY: {heard[-60:]}".encode("ascii", "replace").decode(),
                            (10, view.shape[0] - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 255, 200), 2)
            if self.spelling:
                cv2.putText(view, f"SPELLING: {self.spelled}_", (10, view.shape[0] - 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 200, 0), 2)
            if self.recording:
                cv2.circle(view, (view.shape[1] - 25, 25), 12, (0, 0, 255), -1)
                cv2.putText(view, "REC", (view.shape[1] - 85, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            elif self.busy > 0:
                cv2.putText(view, "Reading lips...", (10, 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
            cv2.imshow("Lipread", view)
            k = cv2.waitKey(1) & 0xFF
            if k in (ord("q"), ord("Q")) or cv2.getWindowProperty("Lipread", cv2.WND_PROP_VISIBLE) < 1:
                break
            if enroll and not self.recording:
                if k in (ord("s"), ord("S")) and not enroll.started:
                    enroll.skip_setup()
                    self.enroll = None
                    self.say("Setup skipped. Run with --setup to do it later.", 4)
                elif k in (ord("n"), ord("N")) and enroll.started and not enroll.finished:
                    enroll.skip_sound()
                    self.say("Skipped that sound.")
                    if enroll.finished:
                        threading.Thread(target=self._finish_setup, daemon=True).start()
                elif k in (ord("r"), ord("R")) and enroll.started:
                    enroll.redo()
                    self.say("OK - record that one again.")

    def _finish_jobs(self):
        if self.letter_listener:
            self.letter_listener.stop()
        self.jobs.put(None)
        self.worker.join()
        if self.daily:
            kept = self.daily.finish()
            if kept:
                print(f"{kept} well-read clips kept since the last tuning (data/profiles/{self.args.user}/daily). "
                      f"To learn from them:  tools\\personalize.py daily {self.args.user}")


def main():
    parser = build_parser(__doc__)
    args = parser.parse_args()
    if args.review:
        if args.record or args.file or args.report:
            parser.error("--review requires webcam dictation")
        if any(key.lower() in ("<f4>", "<f5>", "<f6>") for key in (args.hotkey, args.again_key)):
            parser.error("--review reserves F4, F5 and F6")

    os.chdir(HERE)
    sys.path.insert(0, HERE)
    if not os.path.isfile(os.path.join("benchmarks", "LRS3", "models", "LRS3_V_WER19.1", "model.pth")):
        sys.exit("Model files are missing. Run:  python download_models.py")

    if args.report:
        import enrollment
        rec = make_recognizer(args, phrases=False)
        print(enrollment.make_report(args.user, rec))
        build_library(args.user, rec)
        return
    if args.file:
        rec = make_recognizer(args)
        text, from_book = rec.transcribe_takes(args.file)
        print(text + ("  [phrasebook]" if from_book else ""))
        if rec.alternatives[1:]:
            print("other guesses: " + " | ".join(rec.alternatives[1:]))
        return
    App(args).run_session()


if __name__ == "__main__":
    main()
