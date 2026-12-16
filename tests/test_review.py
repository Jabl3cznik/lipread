"""Simulate complete camera jobs without weights, keyboard access or a camera."""
import queue
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import daily
import lipread_app as app
from app_config import build_parser


class ReviewTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        s = self.s = app.App.__new__(app.App)
        s.tmpdir = tmp.name
        s.args = build_parser("test").parse_args(["--review"])
        s.rec = Mock(takes=[1], alternatives=["HELLO", "HELP", "HELP"], confidence=0.1)
        s.keyboard = Mock()
        s.cleanup = app.tidy
        s.draft = s.live = s.faces = s.daily = s.enroll = s.context = None
        s.recording = s.spelling = s.again_take = False
        s.last_typed = ""
        s.busy = 0
        s.jobs = queue.Queue()
        s.say = Mock()

    def drain(self):
        s = self.s
        s.jobs.put(None)
        with patch.dict("sys.modules", recognizer=Mock(UNSURE=0.5), context=Mock(OWN="own")), \
                patch.object(app, "write_clip", lambda frames, path: Path(path).write_bytes(b"fixture")):
            s._worker()
        self.assertEqual(s.busy, 0)

    def read(self, raw="HELLO", again=False, book=False):
        s = self.s
        s.rec.again.return_value = s.rec.transcribe.return_value = (raw, book)
        s.jobs.put(([(0, None), (1, None)], ([], None), again))
        s.busy += 1
        self.drain()

    def test_choice_types_once_only_on_acceptance(self):
        s = self.s
        s.context = Mock()
        self.read()
        s.keyboard.type.assert_not_called()
        s.context.add.assert_not_called()
        self.assertEqual(s.draft.choices, ("Hello.", "Help."))
        self.assertIn("Check wording", s.draft.panel("F10")[0][0])
        s.toggle()
        self.assertFalse(s.recording)
        s.next_choice()
        s.accept()
        s.accept()
        self.drain()
        s.keyboard.type.assert_called_once_with("Help. ")
        s.context.add.assert_called_once_with("own", "Help.")
        s.rec.learn.assert_not_called()
        self.assertIsNone(s.draft)
        self.assertFalse(list(Path(s.tmpdir).iterdir()))

    def test_discard_skips_learning_and_training(self):
        s = self.s
        s.daily = Mock()
        s.args.learn = True
        self.read()
        self.assertTrue(Path(s.draft.clip).exists())
        s.discard()
        self.drain()
        self.assertFalse(list(Path(s.tmpdir).iterdir()))
        s.rec.learn.assert_not_called()
        s.keyboard.type.assert_not_called()
        s.daily.reviewed.assert_not_called()

    def test_retry_keeps_old_choice_on_empty_result(self):
        s = self.s
        self.read()
        s.toggle_again()
        self.assertTrue(s.recording and s.again_take)
        s.accept()
        self.assertTrue(s.jobs.empty())
        s.recording = False
        self.read("", again=True)
        self.assertEqual(s.draft.text, "Hello.")
        self.read("HELP", again=True)
        self.assertEqual(s.draft.text, "Help.")
        s.keyboard.type.assert_not_called()
        s.keyboard.tap.assert_not_called()

    def test_reviewed_daily_uses_selected_text(self):
        s = self.s
        s.args.learn = True
        with tempfile.TemporaryDirectory() as root, patch("daily.folder", return_value=root):
            s.daily = daily.DailyClips("test", 0.5)
            self.read()
            s.next_choice()
            s.accept()
            self.drain()
            s.rec.learn.assert_called_once_with("Help.")
            self.assertEqual([r[2:] for r in daily.rows("test")], [("Help.", "reviewed")])

    def test_list_preserves_names(self):
        self.s.args.list = "names.txt"
        self.s.rec.alternatives = ["Jo", "McKay"]
        self.read("Jo", book=True)
        self.s.next_choice()
        self.assertEqual(self.s.draft.text, "McKay")

    def test_windows_review_keys_ignore_repeats_and_modifiers(self):
        s = self.s
        self.read()
        s.hotkey = Mock()
        s.review_keys_down = set()
        event = Mock(vkCode=0x75, flags=0)
        with patch("ctypes.windll", create=True) as win:
            win.user32.GetAsyncKeyState.return_value = 0x8000
            s._review_key(0x100, event)
            self.assertTrue(s.jobs.empty())
            win.user32.GetAsyncKeyState.return_value = 0
            for message in (0x100, 0x100, 0x101):
                s._review_key(message, event)
        self.assertEqual(s.hotkey.suppress_event.call_count, 3)
        self.assertEqual(s.jobs.qsize(), 1)
        self.assertFalse(s.review_keys_down)

    def test_immediate_mode_empty_retry_preserves_previous_text(self):
        s = self.s
        s.args = build_parser("test").parse_args([])
        self.assertFalse(s.args.review)
        self.read()
        self.read("", again=True)
        s.keyboard.type.assert_called_once_with("Hello. ")
        s.keyboard.tap.assert_not_called()
        self.assertEqual(s.last_typed, "Hello. ")

    def test_camera_disconnect_has_bounded_wait(self):
        camera = Mock()
        camera.read.return_value = False, None
        with patch.object(app.time, "monotonic", side_effect=[0, 6]):
            with self.assertRaisesRegex(SystemExit, "Reconnect"):
                self.s._camera_loop(camera)

    def test_failed_output_skips_learning_and_training(self):
        s = self.s
        s.daily = Mock()
        s.args.learn = True
        s.keyboard.type.side_effect = OSError("no focused editor")
        self.read()
        s.accept()
        self.drain()
        s.rec.learn.assert_not_called()
        s.daily.reviewed.assert_not_called()
        self.assertFalse(list(Path(s.tmpdir).iterdir()))

    def test_empty_letter_hint_removes_only_hint(self):
        s = self.s
        s.last_typed = "Keep this. "
        s.rec.with_letters.return_value = "   "
        s._remove = Mock()
        s._read_with_letters("kt", 2)
        s._remove.assert_called_once_with(2)
        s.keyboard.type.assert_not_called()
        self.assertEqual(s.last_typed, "Keep this. ")
