"""Shared helpers for the personal sound library.

  * phones(text)            ARPAbet phones of a sentence (CMU dictionary, stress removed)
  * pick_library(rows, n)   choose the sentences that cover every English sound best
                            (stands in for the setup recordings when testing on old clips)
  * transform(video, p)     the per-person video calibration (zoom, shift, speed, contrast)
"""
import re
from collections import Counter

import torch
import torch.nn.functional as F

_CMU = None
PHONES = ("AA AE AH AO AW AY B CH D DH EH ER EY F G HH IH IY JH K L M N NG OW OY P R S SH T TH UH UW V W Y Z ZH").split()


def cmu():
    global _CMU
    if _CMU is None:
        import cmudict
        _CMU = cmudict.dict()
    return _CMU


def word_phones(w):
    p = cmu().get(w.lower().strip("'"))
    return [re.sub(r"\d", "", x) for x in p[0]] if p else []


def phones(text):
    return [ph for w in re.sub(r"[^a-zA-Z' ]+", " ", text).split() for ph in word_phones(w)]


def pick_library(rows, n=44, min_each=3):
    """rows: [(id, text)]. Greedy: each step takes the sentence that adds the most
    still-missing sound occurrences (every sound wanted min_each times), until n sentences."""
    need = Counter({p: min_each for p in PHONES})
    left = list(rows)
    chosen = []
    while left and len(chosen) < n:
        def gain(r):
            c = Counter(phones(r[1]))
            return sum(min(c[p], need[p]) for p in c), len(c)
        best = max(left, key=gain)
        left.remove(best)
        chosen.append(best)
        for p, k in Counter(phones(best[1])).items():
            need[p] = max(need[p] - k, 0)
    return chosen, {p: min_each - need[p] for p in PHONES}


IDENTITY = {"zoom": 1.0, "dy": 0, "dx": 0, "speed": 1.0, "contrast": 0}


def transform(v, p):
    """v: uint8 or float (T,88,88) mouth crops, 0-255. Returns float (T',88,88), 0-255.
    zoom > 1 enlarges the mouth; dy/dx move the picture (pixels); speed > 1 plays faster;
    contrast 1 rescales each clip to the brightness and contrast the model was trained on."""
    x = v.float()
    T = x.shape[0]
    if p.get("speed", 1.0) != 1.0:
        n = max(int(round(T / p["speed"])), 2)
        idx = torch.clamp(torch.round(torch.arange(n) * p["speed"]).long(), 0, T - 1)
        x = x[idx]
    z = p.get("zoom", 1.0)
    dy, dx = int(p.get("dy", 0)), int(p.get("dx", 0))
    if z != 1.0 or dy or dx:
        S = int(round(88 * z))
        y = F.interpolate(x[:, None], size=(S, S), mode="bilinear", align_corners=False)[:, 0]
        canvas = x.mean((1, 2), keepdim=True).expand(-1, 88 + 2 * S, 88 + 2 * S).clone()
        o = S + (88 - S) // 2
        canvas[:, o + dy:o + dy + S, o + dx:o + dx + S] = y
        x = canvas[:, S:S + 88, S:S + 88]
    if p.get("contrast", 0):
        m, s = x.mean(), x.std().clamp(min=1.0)
        x = ((x - m) / s * (0.165 * 255) + 0.421 * 255).clamp(0, 255)
    return x
