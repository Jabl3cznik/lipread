"""Personal sound library: how every English sound looks when THIS person speaks.

Built from the first-time setup recordings (data/profiles/<name>/clips.tsv): the
known text of each word and sentence clip is lined up with the video (by the lip
reader's own CTC output), every word is split into its sounds (CMU dictionary),
and for each sound the library keeps
  * a picture: the person's most typical mouth shape for that sound,
  * a fingerprint: the lip reader's encoder output averaged over that sound.
From the fingerprints it lists which sounds look alike for this person, and can
warn when two words of a --list look alike for them.

  python tools/sound_library.py <profile_dir> [--weights model.pth]
writes library.pt, library.png (picture of every sound) and library.txt.
"""
import os
import re
import sys

import numpy as np
import torch
from torchaudio.functional import forced_align, merge_tokens

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "bench"))
from soundlib import word_phones, PHONES  # noqa: E402

# ARPAbet -> (IPA, example word)
NAMES = {"P": ("p", "pen"), "B": ("b", "bat"), "M": ("m", "man"), "F": ("f", "fish"), "V": ("v", "van"),
         "W": ("w", "wet"), "R": ("r", "red"), "SH": ("ʃ", "shoe"), "ZH": ("ʒ", "pleasure"),
         "CH": ("tʃ", "check"), "JH": ("dʒ", "judge"), "TH": ("θ", "thin"), "DH": ("ð", "this"),
         "T": ("t", "top"), "D": ("d", "dog"), "S": ("s", "sun"), "Z": ("z", "zoo"), "N": ("n", "no"),
         "L": ("l", "leg"), "Y": ("j", "yes"), "K": ("k", "kite"), "G": ("g", "gift"), "NG": ("ŋ", "sing"),
         "HH": ("h", "hat"), "IY": ("iː", "see"), "IH": ("ɪ", "sit"), "EH": ("e", "bed"), "AE": ("æ", "cat"),
         "AA": ("ɑː", "car"), "AO": ("ɔː", "saw"), "UH": ("ʊ", "book"), "UW": ("uː", "food"),
         "AH": ("ʌ", "cup"), "ER": ("ɜː", "bird"), "EY": ("eɪ", "day"), "AY": ("aɪ", "my"),
         "OY": ("ɔɪ", "boy"), "AW": ("aʊ", "now"), "OW": ("əʊ", "go")}

# sounds that look the same for everyone (lip-reading textbooks)
GENERIC = [{"P", "B", "M"}, {"F", "V"}, {"TH", "DH"}, {"T", "D", "N", "L", "S", "Z"}, {"SH", "ZH", "CH", "JH"},
           {"K", "G", "NG", "HH"}, {"W"}, {"R"}, {"Y"}, {"IY", "IH", "EY", "EH", "AE"},
           {"AA", "AH", "AY", "AW"}, {"UW", "UH", "OW", "AO", "OY", "ER"}]
GROUP = {p: i for i, g in enumerate(GENERIC) for p in g}


def align_phones(model, tok, enc, text):
    """[(phone, first_frame, last_frame+1)] for a clip whose text is known."""
    words = [w for w in re.sub(r"[^a-zA-Z' ]+", " ", text).lower().split()]
    toks = [tok(w) for w in words]
    flat = [t for tk in toks for t in tk]
    with torch.no_grad():
        lp = model.ctc.log_softmax(enc[None])
    T = lp.shape[1]
    if not flat or T < 2 * len(flat):
        return []
    ali, sc = forced_align(lp, torch.tensor([flat], dtype=torch.int32), blank=0)
    spans = merge_tokens(ali[0], sc[0].exp())
    if len(spans) != len(flat):
        return []
    peaks, k = [], 0
    for w, tk in zip(words, toks):
        if tk:
            peaks.append((w, spans[k].start, spans[k + len(tk) - 1].end))
            k += len(tk)
    out = []
    for i, (w, a, b) in enumerate(peaks):
        lo = (peaks[i - 1][2] + a) // 2 if i else max(a - 6, 0)
        hi = (b + peaks[i + 1][1]) // 2 if i + 1 < len(peaks) else min(b + 6, T)
        ph = word_phones(w)
        if not ph or hi <= lo:
            continue
        cuts = np.linspace(lo, hi, len(ph) + 1)
        for j, p in enumerate(ph):
            s, e = int(round(cuts[j])), max(int(round(cuts[j + 1])), int(round(cuts[j])) + 1)
            out.append((p, s, min(e, T)))
    return out


IPA2ARPA = {ipa: arpa for arpa, (ipa, _) in NAMES.items()}
IPA2ARPA.update({"ɒ": "AA", "ə": "AH"})  # setup sounds the CMU dictionary merges


def sound_peak(crops):
    """frames of an isolated-sound clip where the mouth is furthest from its resting shape."""
    x = crops.float()
    rest = x[:3].mean(0)
    d = (x - rest).abs().mean((1, 2))
    k = int(torch.argmax(d))
    return max(k - 2, 0), min(k + 3, len(x)), k


def build(entries, model, tok, sounds=()):
    """entries: [(crops uint8 (T,88,88), enc (T,768), text)] word / sentence clips;
    sounds: [(crops, enc, arpabet)] isolated-sound clips (the setup's step 1), optional.
    -> library dict {phone: {"n", "fp", "image"}}."""
    occ, peak = {}, {}
    for crops, enc, text in entries:
        for p, s, e in align_phones(model, tok, enc, text):
            occ.setdefault(p, []).append((enc[s:e].mean(0), crops[(s + e - 1) // 2]))
    for crops, enc, p in sounds:
        s, e, k = sound_peak(crops)
        occ.setdefault(p, []).append((enc[s:e].mean(0), crops[k]))
        peak[p] = crops[k]  # the clearest picture of the sound
    lib = {}
    for p, lst in occ.items():
        fps = torch.stack([f for f, _ in lst])
        mean = fps.mean(0)
        typical = int(torch.argmax(torch.nn.functional.cosine_similarity(fps, mean[None])))
        lib[p] = {"n": len(lst), "fp": mean, "image": peak.get(p, lst[typical][1]).clone()}
    return lib


def similarity(lib):
    ps = [p for p in PHONES if p in lib]
    F = torch.nn.functional.normalize(torch.stack([lib[p]["fp"] for p in ps]), dim=1)
    return ps, (F @ F.T).numpy()


def phone_vec(lib, p):
    if p in lib:
        return lib[p]["fp"]
    same = [lib[q]["fp"] for q in GENERIC[GROUP[p]] if q in lib] if p in GROUP else []
    return torch.stack(same).mean(0) if same else None


def word_distance(lib, w1, w2):
    """DTW distance between two words, each as the sequence of this person's sound fingerprints.
    Small = the two words look alike for this person. None if a word is not in the dictionary."""
    a = [phone_vec(lib, p) for p in word_phones(w1)]
    b = [phone_vec(lib, p) for p in word_phones(w2)]
    if not a or not b or any(x is None for x in a + b):
        return None
    A = torch.nn.functional.normalize(torch.stack(a), dim=1)
    B = torch.nn.functional.normalize(torch.stack(b), dim=1)
    return dtw(1 - (A @ B.T).numpy())


def generic_distance(w1, w2):
    """the same, with the textbook look-alike groups instead of the person's fingerprints."""
    a, b = word_phones(w1), word_phones(w2)
    if not a or not b:
        return None
    C = np.array([[0.0 if GROUP.get(x, -1) == GROUP.get(y, -2) else 1.0 for y in b] for x in a])
    return dtw(C)


def dtw(C):
    n, m = C.shape
    D = np.full((n + 1, m + 1), np.inf)
    L = np.zeros((n + 1, m + 1))
    D[0, 0] = 0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            k = min(((D[i - 1, j - 1], L[i - 1, j - 1]), (D[i - 1, j], L[i - 1, j]), (D[i, j - 1], L[i, j - 1])))
            D[i, j], L[i, j] = k[0] + C[i - 1, j - 1], k[1] + 1
    return float(D[n, m] / L[n, m])


def look_alike_sounds(lib, top=12):
    """pairs of sounds that look most alike for this person, flagged if textbooks call them different."""
    ps, S = similarity(lib)
    pairs = [(S[i, j], ps[i], ps[j]) for i in range(len(ps)) for j in range(i + 1, len(ps))]
    pairs.sort(reverse=True)
    return [(a, b, float(s), GROUP.get(a) == GROUP.get(b)) for s, a, b in pairs[:top]]


def list_warnings(lib, words, limit=10):
    """word pairs of a --list that look most alike for this person."""
    words = list(dict.fromkeys(w.strip().lower() for w in words if w.strip()))
    res = []
    for i in range(len(words)):
        for j in range(i + 1, len(words)):
            d = word_distance(lib, words[i], words[j])
            if d is not None:
                res.append((d, words[i], words[j]))
    return sorted(res)[:limit]


def picture(lib, path):
    """one tile per sound: the person's mouth shape, labelled."""
    import cv2
    ps = [p for p in PHONES if p in lib]
    cols = 8
    rows = (len(ps) + cols - 1) // cols
    W, H = 110, 120
    img = np.full((rows * H, cols * W), 255, np.uint8)
    for k, p in enumerate(ps):
        r, c = divmod(k, cols)
        tile = lib[p]["image"].numpy().astype(np.uint8)
        img[r * H + 2:r * H + 90, c * W + 11:c * W + 99] = tile
        ipa, ex = NAMES[p]
        cv2.putText(img, f"{p} ({ex})", (c * W + 6, r * H + 108), cv2.FONT_HERSHEY_SIMPLEX, 0.38, 0, 1)
    cv2.imwrite(path, img)


def report(lib):
    lines = ["Your sound library", "", "Sounds recorded (times seen in your setup clips):"]
    lines.append("  " + ", ".join(f"{p}/{NAMES[p][1]} {lib[p]['n']}" for p in PHONES if p in lib))
    miss = [p for p in PHONES if p not in lib]
    if miss:
        lines.append("  not seen: " + ", ".join(f"{p}/{NAMES[p][1]}" for p in miss))
    lines += ["", "Sounds that look most alike when you speak:"]
    for a, b, s, usual in look_alike_sounds(lib):
        note = "(alike for everyone)" if usual else "<- usually different: try to show this one more clearly"
        lines.append(f"  {a}/{NAMES[a][1]:8s} ~ {b}/{NAMES[b][1]:8s} {s:.2f}  {note}")
    return "\n".join(lines)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("profile")
    ap.add_argument("--weights")
    a = ap.parse_args()
    sys.path.insert(0, os.path.dirname(HERE))
    os.chdir(os.path.dirname(HERE))
    from recognizer import Recognizer
    rec = Recognizer(weights=a.weights)
    rows = [l.rstrip("\n").split("\t") for l in open(os.path.join(a.profile, "clips.tsv"), encoding="utf-8")
            if l.strip()]
    entries, sounds = [], []
    for name, path, ipa, step, text in rows:
        if not os.path.exists(path) or (step != "sound" and not text):
            continue
        lm = rec.pipe.landmarks_detector(path)
        raw = rec.pipe.dataloader.load_data(path, lm, transform=False)  # T,96,96 uint8 mouth crops
        crops = raw[:, 4:92, 4:92].to(torch.uint8)  # the model's centre 88x88
        enc = rec.encode_video(((crops.float() / 255 - 0.421) / 0.165).unsqueeze(0))
        if step == "sound":
            if ipa in IPA2ARPA:  # diphthongs like /ɪə/ have no single ARPAbet sound
                sounds.append((crops, enc, IPA2ARPA[ipa]))
        else:
            entries.append((crops, enc, text))
        print(f"  {name}: {text or '/' + ipa + '/'}")
    lib = build(entries, rec.model, rec.tok, sounds)
    torch.save(lib, os.path.join(a.profile, "library.pt"))
    picture(lib, os.path.join(a.profile, "library.png"))
    text = report(lib)
    open(os.path.join(a.profile, "library.txt"), "w", encoding="utf-8").write(text)
    print(text)


if __name__ == "__main__":
    main()
