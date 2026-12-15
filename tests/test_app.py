import contextlib
import hashlib
import io
import queue
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import cv2
import numpy as np

from lipread import daily
from lipread import download as models
from lipread import app
from lipread.cli import build_parser
from lipread.text_output import tidy


class AppTests(unittest.TestCase):
    def test_retention_options(self):
        parser = build_parser("test")
        for flags, result in [
            ([], (False, False)),
            (["--daily"], (True, False)),
            (["--learn"], (False, True)),
            (["--daily", "--learn", "--no-learn", "--no-daily"], (False, False)),
        ]:
            args = parser.parse_args(flags)
            self.assertEqual((args.daily, args.learn), result)

    def test_profile_learning_requires_opt_in(self):
        parser = build_parser("test")
        with tempfile.TemporaryDirectory() as root, patch("lipread.enrollment.profile_dir", return_value=root), \
                patch.dict("sys.modules", {"lipread.recognizer": Mock()}) as modules:
            for flags in ([], ["--learn"]):
                app.make_recognizer(parser.parse_args(["--spell-key", ""] + flags))
                learned = modules["lipread.recognizer"].Recognizer.call_args.kwargs["learned"]
                self.assertEqual(learned, str(Path(root, "learned.txt")) if flags else None)

    def test_uncertain_daily_clip_is_dropped(self):
        with tempfile.TemporaryDirectory() as root, patch("lipread.daily.folder", return_value=root):
            clips = daily.DailyClips("test", 0.5)
            path = Path(root, "clip.mp4")
            path.write_bytes(b"fixture")
            clips.reading(str(path), "example", 0.1)
            clips.finish()
            self.assertEqual(list(Path(root).iterdir()), [])

    def test_camera_failure_cleans_session(self):
        session = app.App.__new__(app.App)
        session.args = build_parser("test").parse_args([])
        session.listener = session.hotkey = Mock()
        session.letter_listener = session.daily = None
        session.jobs = queue.Queue()
        session.worker = threading.Thread(target=session._worker, daemon=True)
        with patch.object(cv2, "VideoCapture") as camera, patch.object(cv2, "destroyAllWindows"):
            camera.return_value.isOpened.return_value = False
            with self.assertRaisesRegex(SystemExit, "camera"):
                session.run_session()
            camera.return_value.release.assert_called_once()
            self.assertFalse(session.worker.is_alive())
            self.assertFalse(Path(session.tmpdir).exists())

    def test_retime_and_video_round_trip(self):
        frames = [(i / 30, np.full((64, 64), i, np.uint8)) for i in range(31)]
        images = app.retime_to_fps(frames)
        self.assertEqual(len(images), 25)
        with tempfile.TemporaryDirectory() as root:
            path = str(Path(root, "clip.mp4"))
            app.write_clip(images, path)
            cap = cv2.VideoCapture(path)
            try:
                self.assertTrue(cap.read()[0])
                self.assertEqual(cap.get(cv2.CAP_PROP_FPS), 25)
            finally:
                cap.release()

    def test_first_letter_correction(self):
        session = app.App.__new__(app.App)
        session.args = build_parser("test").parse_args([])
        session.enroll = session.letters = None
        session.last_typed = "Wrong text"
        session.rec = Mock(takes=[1])
        session.jobs = queue.Queue()
        session.busy = 0
        session.say = Mock()
        keyboard = Mock()
        keyboard.Key.space = object()
        keyboard.Key.backspace = object()
        with patch.dict("sys.modules", pynput=Mock(keyboard=keyboard)):
            session.toggle_letters()
            session._letter_key(Mock(char="a"))
            session._letter_key(keyboard.Key.space)
            session._letter_key(keyboard.Key.backspace)
            session._letter_key(Mock(char="?"))
            session.toggle_letters()
        self.assertEqual(session.jobs.get_nowait(), ("letters", "a?", 2))
        keyboard.Listener.return_value.stop.assert_called_once()

    def test_tidy(self):
        self.assertEqual(tidy(" I saw SOME ONE "), "I saw someone.")
        self.assertEqual(tidy("   "), "")
        self.assertEqual(tidy("can i?"), "Can I?")


class DownloadTests(unittest.TestCase):
    def test_replace_only_verified_files(self):
        with tempfile.TemporaryDirectory() as root:
            dest = Path(root, "checkpoint")
            dest.write_bytes(b"old")
            digest = hashlib.sha256(b"new").hexdigest()
            for data in (b"bad", b"new"):
                response = io.BytesIO(data)
                response.headers = {}
                check = self.assertRaises(ValueError) if data == b"bad" else contextlib.nullcontext()
                with patch("urllib.request.urlopen", return_value=response), check:
                    models.download("https://example.invalid", dest, digest)
                self.assertEqual(dest.read_bytes(), b"old" if data == b"bad" else b"new")
                self.assertEqual(list(Path(root).iterdir()), [dest])

    def test_git_metadata_and_json(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root, "model.json")
            for data, valid in [(b"{}", True), (b"[1,2,{}]", True), (b"oops", False)]:
                path.write_bytes(data)
                oid = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
                self.assertEqual(models.verified(path, oid), valid)
                self.assertFalse(models.verified(path, "0" * 40))


if __name__ == "__main__":
    unittest.main()
