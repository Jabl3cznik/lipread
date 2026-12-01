"""Silent dictation from lip movements.

Press the hotkey (F9 by default), mouth a sentence, press it again.
The text is typed wherever your cursor is.

Based on Chaplin (https://github.com/amanvirparhar/chaplin, MIT license),
with these changes:
  * records at the full camera resolution instead of 213x160 pixels,
    and without heavy JPEG compression
  * re-times every recording to exactly 25 frames per second, the rate the
    model was trained on (Chaplin recorded 16 fps and fed it in as if it were 25)
  * shows a live lighting / distance / angle check before you record
  * works without Ollama: if the cleanup AI is not running, the raw
    lip-reading result is typed instead of nothing
  * default hotkey is F9, because pressing Alt alone opens the menu bar in
    many Windows programs (e.g. Notepad) and the typed text then goes to the menu
"""
import argparse
import os
import queue
import sys
import tempfile
import threading
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_CONFIG = os.path.join("configs", "LRS3_V_WER19.1.ini")
MODEL_FPS = 25
MIN_SECONDS = 1.0  # clips shorter than ~1 s are unreliable

CLEANUP_PROMPT = (
    "You fix the output of a lip-reading model. The input is in all caps and may "
    "contain words that were misread because they look similar on the lips "
    "(for example p/b/m, f/v, t/d/n). Change only words that clearly do not fit; "
    "keep the other words and the word order. Do not add new content. "
    "Return only the corrected sentence with normal capitalization and punctuation."
)


# ----------------------------------------------------------------------------
# Live camera check
# ----------------------------------------------------------------------------
class FaceCheck:
    """Cheap per-frame check of lighting, distance and head angle."""

    def __init__(self):
        import mediapipe as mp
        self.det = mp.solutions.face_detection.FaceDetection(
            model_selection=0, min_detection_confidence=0.5)

    def __call__(self, bgr):
        h, w = bgr.shape[:2]
        res = self.det.process(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        if not res.detections:
            return False, "No face found - look at the camera"
        d = res.detections[0].location_data
        box = d.relative_bounding_box
        x0, y0 = max(int(box.xmin * w), 0), max(int(box.ymin * h), 0)
        x1, y1 = min(int((box.xmin + box.width) * w), w), min(int((box.ymin + box.height) * h), h)
        if box.width < 0.20:
            return False, "Move closer to the camera"
        face = cv2.cvtColor(bgr[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
        if face.size == 0:
            return False, "Move into the middle of the picture"
        light = float(face.mean())
        if light < 70:
            return False, "Too dark - put a light in front of you"
        if light > 215:
            return False, "Too bright - reduce the light on your face"
        kp = d.relative_keypoints  # 0 right eye, 1 left eye, 2 nose tip, 3 mouth
        eye_mid = (kp[0].x + kp[1].x) / 2
        eye_dist = abs(kp[0].x - kp[1].x) or 1e-6
        if abs(kp[2].x - eye_mid) / eye_dist > 0.25:
            return False, "Turn your face straight to the camera"
        return True, "Ready"


# ----------------------------------------------------------------------------
# Recording helpers
# ----------------------------------------------------------------------------
def retime_to_fps(frames, fps=MODEL_FPS):
    """frames: list of (timestamp, gray image). Returns images at exactly `fps`,
    so speech in the clip moves at its real speed whatever the camera delivered."""
    if len(frames) < 2:
        return [f for _, f in frames]
    t0 = frames[0][0]
    times = np.array([t - t0 for t, _ in frames])
    n_out = max(int(round(times[-1] * fps)), 1)
    out = []
    j = 0
    for k in range(n_out):
        t = k / fps
        while j + 1 < len(times) and abs(times[j + 1] - t) <= abs(times[j] - t):
            j += 1
        out.append(frames[j][1])
    return out


def write_clip(images, path, fps=MODEL_FPS):
    h, w = images[0].shape[:2]
    vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h), False)
    for im in images:
        vw.write(im)
    vw.release()


def load_personal(vsr, weights):
    """Swap in a model tuned to one person by tools/personalize.py."""
    if weights:
        import torch
        vsr.model.model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=False))
        vsr.model.model.eval()
        print(f"Using personal model: {weights}")


def enhance(gray):
    """Contrast boost for dim rooms (CLAHE on brightness)."""
    return cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)


# ----------------------------------------------------------------------------
# Text cleanup
# ----------------------------------------------------------------------------
def tidy(text):
    text = text.strip().lower()
    if not text:
        return ""
    text = text[0].upper() + text[1:]
    text = text.replace(" i ", " I ").replace(" i'", " I'")
    if text[-1] not in ".?!":
        text += "."
    return text


class Cleanup:
    def __init__(self, model):
        self.model = model
        self.client = None
        if model:
            try:
                import ollama
                self.client = ollama.Client()
                self.client.list()  # fails fast if Ollama is not running
            except Exception:
                print("Ollama is not running - raw lip-reading text will be typed.")
                self.client = None

    def __call__(self, raw):
        if not raw.strip():
            return ""
        if self.client is None:
            return tidy(raw)
        try:
            r = self.client.chat(model=self.model, think=False, messages=[
                {"role": "system", "content": CLEANUP_PROMPT},
                {"role": "user", "content": raw}])
            text = r["message"]["content"].strip().strip('"')
            return tidy(text) if text else tidy(raw)
        except Exception as e:
            print(f"Cleanup failed ({e}); typing raw text.")
            return tidy(raw)


# ----------------------------------------------------------------------------
# App
# ----------------------------------------------------------------------------
class App:
    def __init__(self, args):
        import torch
        from pynput import keyboard
        from pipelines.pipeline import InferencePipeline

        self.args = args
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        print(f"Loading lip-reading model on {device} ...")
        self.vsr = InferencePipeline(MODEL_CONFIG, detector="mediapipe",
                                     face_track=True, device=device)
        load_personal(self.vsr, args.weights)
        self.cleanup = Cleanup(None if args.no_cleanup else args.cleanup_model)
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
        self.frames = []
        self.jobs = queue.Queue()
        self.busy = 0
        self.tmpdir = tempfile.mkdtemp(prefix="lipread_")
        threading.Thread(target=self._worker, daemon=True).start()
        self.hotkey = keyboard.GlobalHotKeys({args.hotkey: self.toggle})
        self.hotkey.start()

    def toggle(self):
        if not self.recording:
            self.frames = []
            self.recording = True
        else:
            self.recording = False
            frames, self.frames = self.frames, []
            if not frames or frames[-1][0] - frames[0][0] < MIN_SECONDS:
                print("Too short - mouth at least one full second.")
            elif self.sentences:
                self._save_training_clip(frames)
            else:
                self.busy += 1
                self.jobs.put(frames)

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

    def _worker(self):
        n = 0
        while True:
            frames = self.jobs.get()
            try:
                n += 1
                path = os.path.join(self.tmpdir, f"clip{n}.mp4")
                write_clip(retime_to_fps(frames), path)
                t = time.time()
                raw = self.vsr(path)
                text = self.cleanup(raw)
                print(f"RAW: {raw}\nTYPED: {text}   ({time.time() - t:.1f}s)\n")
                if text:
                    self.keyboard.type(text + " ")
                os.remove(path)
            except Exception as e:
                print(f"Could not read that clip: {e}")
            finally:
                self.busy -= 1

    def run(self):
        cam = cv2.VideoCapture(self.args.camera, cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY)
        cam.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cam.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        if not cam.isOpened():
            sys.exit("Could not open the camera. Close other apps using it (Zoom, Teams) and try again.")
        key_name = self.args.hotkey.strip("<>").upper()
        print(f"\nReady. Press {key_name} to start, mouth a sentence, press {key_name} again."
              "\nClick the camera window and press Q to quit.\n")
        ok, status, i = False, "", 0
        while True:
            got, frame = cam.read()
            if not got:
                time.sleep(0.01)
                continue
            now = time.time()
            if i % 5 == 0:
                ok, status = self.check(frame)
            i += 1
            if self.recording:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                self.frames.append((now, enhance(gray) if self.args.enhance else gray))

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
            if self.recording:
                cv2.circle(view, (view.shape[1] - 25, 25), 12, (0, 0, 255), -1)
                cv2.putText(view, "REC", (view.shape[1] - 85, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            elif self.busy > 0:
                cv2.putText(view, "Reading lips...", (10, view.shape[0] - 15),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
            cv2.imshow("Lipread", view)
            k = cv2.waitKey(1) & 0xFF
            if k in (ord("q"), ord("Q")) or cv2.getWindowProperty("Lipread", cv2.WND_PROP_VISIBLE) < 1:
                break
        cam.release()
        cv2.destroyAllWindows()
        self.hotkey.stop()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hotkey", default="<f9>", help="pynput hotkey, e.g. <f9>, <alt>, <ctrl>+<alt>+l")
    ap.add_argument("--camera", type=int, default=0, help="camera number if you have more than one")
    ap.add_argument("--cleanup-model", default="qwen3:4b", help="Ollama model used to fix the text")
    ap.add_argument("--no-cleanup", action="store_true", help="type the raw lip-reading text")
    ap.add_argument("--enhance", action="store_true", help="contrast boost for dim rooms")
    ap.add_argument("--weights", help="personal model made by tools/personalize.py")
    ap.add_argument("--record", metavar="SENTENCES.txt",
                    help="recording mode: show each sentence, save clips to data/my_recordings for tuning")
    ap.add_argument("--file", help="read a video file instead of the camera, print the text and exit")
    args = ap.parse_args()

    os.chdir(HERE)
    sys.path.insert(0, HERE)
    if not os.path.isfile(os.path.join("benchmarks", "LRS3", "models", "LRS3_V_WER19.1", "model.pth")):
        sys.exit("Model files are missing. Run:  python download_models.py")

    if args.file:
        import torch
        from pipelines.pipeline import InferencePipeline
        vsr = InferencePipeline(MODEL_CONFIG, detector="mediapipe", face_track=True,
                                device=torch.device("cuda:0" if torch.cuda.is_available() else "cpu"))
        load_personal(vsr, args.weights)
        print(vsr(args.file))
        return
    App(args).run()


if __name__ == "__main__":
    main()
