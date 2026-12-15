"""Model-free checks for the full dependency environment."""
import tempfile
import unittest
from pathlib import Path

import mediapipe as mp
import numpy as np
import torch

from lipread import profile_weights
from lipread.recognizer import Recognizer
from lipread.scoring import parse_template
from pipelines.pipeline import InferencePipeline  # noqa: F401 (checks the vendored pipeline imports)


class PipelineTests(unittest.TestCase):
    def test_face_mesh_on_blank_frame(self):
        with mp.solutions.face_mesh.FaceMesh() as mesh:
            result = mesh.process(np.zeros((120, 120, 3), dtype=np.uint8))
            self.assertIsNone(result.multi_face_landmarks)

    def test_template(self):
        self.assertEqual(parse_template("{call|text} {Sam|Pat} now"),
                         [["call", "text"], ["Sam", "Pat"], ["now"]])

    def test_profile_round_trip(self):
        with tempfile.TemporaryDirectory() as root:
            model = torch.nn.Linear(2, 1)
            original = {k: v.clone() for k, v in model.state_dict().items()}
            target = dict(original, bias=original["bias"] + 1)
            path = Path(root, "profile.pth")
            profile_weights.save(target, path, original)
            part = profile_weights.load_into(model, path)
            self.assertEqual(list(part), ["bias"])
            torch.testing.assert_close(model.bias, target["bias"])
            torch.testing.assert_close(model.weight, original["weight"])

    def test_disabled_learning(self):
        rec = Recognizer.__new__(Recognizer)
        rec.learned_path = None
        self.assertFalse(rec.learn("sample"))
