"""Blend a tuned model with the original: w = (1 - a) * original + a * tuned.

  python tools/bench/interpolate.py <tuned.pth> <a> <out.pth>

Tuning on a few recordings can make the model forget some of what it knew; a model
part-way between the two often keeps the personal gain and the general skill.
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib import Models  # noqa: E402

tuned_path, a, out = sys.argv[1], float(sys.argv[2]), sys.argv[3]
base = Models(beam=1, load_lm=False).model.state_dict()
tuned = torch.load(tuned_path, map_location="cpu", weights_only=False)
mixed = {k: ((1 - a) * base[k] + a * v) if v.is_floating_point() else v for k, v in tuned.items()}
torch.save(mixed, out)
print(f"saved {out}: {a:.2f} tuned + {1 - a:.2f} original")
