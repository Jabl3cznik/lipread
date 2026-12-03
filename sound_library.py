"""Personal sound library: how every English sound looks when THIS person speaks.

Built from the first-time setup recordings (data/profiles/<name>/clips.tsv): the
known text of each word and sentence clip is lined up with the video (by the lip
reader's own CTC output), every word is split into its sounds (CMU dictionary),
and for each sound the library keeps
  * a picture: the person's most typical mouth shape for that sound,
  * a fingerprint: the lip reader's encoder output averaged over that sound.
From the fingerprints it lists which sounds look alike for this person, and can
warn when two words of a --list look alike for them.

  python sound_library.py <profile_dir> [--weights model.pth]
writes library.pt, library.png (picture of every sound) and library.txt. The app
does this by itself when the setup is finished.
"""
import os
import re
import sys

import numpy as np
import torch
from torchaudio.functional import forced_align, merge_tokens

HERE = os.path.dirname(os.path.abspath(__file__))
PHONES = ("AA AE AH AO AW AY B CH D DH EH ER EY F G HH IH IY JH K L M N NG OW OY P R S SH T TH UH UW V W Y Z ZH").split()
_CMU = None


def word_phones(w):
    """ARPAbet sounds of a word (CMU pronouncing dictionary, stress removed); [] if unknown."""
    global _CMU
    if _CMU is None:
        import cmudict
        _CMU = cmudict.dict()
    p = _CMU.get(w.lower().strip("'"))
    return [re.sub(r"\d", "", x) for x in p[0]] if p else []


def phones(text):
    return [ph for w in re.sub(r"[^a-zA-Z' ]+", " ", text).split() for ph in word_phones(w)]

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


# ---------------------------------------------------------------------------
# Word clips built from the library (no extra recording)
# ---------------------------------------------------------------------------
def phone_streams(entries, model, tok):
    """per library clip: (crops, [(phone, start, end)]) in speaking order."""
    out = []
    for crops, enc, text in entries:
        ph = align_phones(model, tok, enc, text)
        if ph:
            out.append((crops, ph))
    return out


def word_clip(streams, word, rng, pad=3):
    """A clip of `word` made of the longest pieces of its sound sequence that the person
    said in the library (the whole word if they said it). Returns uint8 (T,88,88) or None."""
    target = word_phones(word)
    if not target or not streams:
        return None
    pieces, i = [], 0
    while i < len(target):
        best = []
        for si, (crops, ph) in enumerate(streams):
            seq = [p for p, _, _ in ph]
            for a in range(len(seq)):
                L = 0
                while i + L < len(target) and a + L < len(seq) and seq[a + L] == target[i + L]:
                    L += 1
                if L and (not best or L > best[0][0]):
                    best = [(L, si, a)]
                elif L and L == best[0][0]:
                    best.append((L, si, a))
        if not best:  # a sound the library never saw
            return None
        L, si, a = best[rng.integers(len(best))]
        crops, ph = streams[si]
        pieces.append(crops[ph[a][1]:ph[a + L - 1][2]].float())
        i += L
    first_c, first_ph = streams[0]
    s0 = streams[rng.integers(len(streams))]
    rest = s0[0][:1].float()  # a resting mouth from the start of a library clip
    frames = [rest.expand(pad, -1, -1)]
    for k, piece in enumerate(pieces):
        if k and len(piece) > 1 and len(frames[-1]) > 1:  # soften the join: 1-frame cross-fade
            prev = frames[-1]
            mid = (prev[-1:] + piece[:1]) / 2
            frames[-1] = prev[:-1]
            piece = torch.cat([mid, piece[1:]])
        frames.append(piece)
    frames.append(rest.expand(pad, -1, -1))
    return torch.cat(frames).round().clamp(0, 255).to(torch.uint8)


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


VOWELS = {"AA", "AE", "AH", "AO", "AW", "AY", "EH", "ER", "EY", "IH", "IY", "OW", "OY", "UH", "UW"}


def look_alike_sounds(lib, top=12, min_seen=5):
    """pairs of sounds (consonant with consonant, vowel with vowel, each seen at least min_seen
    times) that look most alike for this person, flagged if textbooks call them different."""
    ps, S = similarity(lib)
    pairs = [(S[i, j], ps[i], ps[j]) for i in range(len(ps)) for j in range(i + 1, len(ps))
             if (ps[i] in VOWELS) == (ps[j] in VOWELS) and min(lib[ps[i]]["n"], lib[ps[j]]["n"]) >= min_seen]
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
    lines += ["", "Sounds that look most alike when you speak (consonants with consonants, vowels with vowels):"]
    for a, b, s, usual in look_alike_sounds(lib):
        note = "(alike for everyone)" if usual else "<- usually told apart; for you they are close"
        lines.append(f"  {a}/{NAMES[a][1]:8s} ~ {b}/{NAMES[b][1]:8s} {s:.2f}  {note}")
    return "\n".join(lines)


def build_for_profile(profile, rec):
    """Build and save the library of a user's setup recordings with a Recognizer. Returns the report."""
    rows = [l.rstrip("\n").split("\t") for l in open(os.path.join(profile, "clips.tsv"), encoding="utf-8")
            if l.strip()]
    entries, sounds = [], []
    for name, path, ipa, step, text in rows:
        if not os.path.exists(path) or (step != "sound" and not text):
            continue
        try:
            lm = rec.pipe.landmarks_detector(path)
            video = rec.pipe.dataloader.load_data(path, lm)  # (1,T,88,88), normalized model input
        except Exception as e:  # no face found etc.
            print(f"  {name}: skipped ({e})")
            continue
        crops = ((video[0] * 0.165 + 0.421) * 255).round().clamp(0, 255).to(torch.uint8)  # pictures
        enc = rec.encode_video(video)
        if step == "sound":
            if ipa in IPA2ARPA:  # diphthongs like /ɪə/ have no single ARPAbet sound
                sounds.append((crops, enc.cpu(), IPA2ARPA[ipa]))
        else:
            entries.append((crops, enc.cpu(), text))
    lib = build(entries, rec.model, rec.tok, sounds)
    torch.save(lib, os.path.join(profile, "library.pt"))
    picture(lib, os.path.join(profile, "library.png"))
    text = report(lib) + f"\n\nPicture of every sound: {os.path.join(profile, 'library.png')}"
    open(os.path.join(profile, "library.txt"), "w", encoding="utf-8").write(text)
    return text


def load(profile):
    path = os.path.join(profile, "library.pt")
    return torch.load(path, weights_only=False) if os.path.exists(path) else None


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("profile")
    ap.add_argument("--weights")
    a = ap.parse_args()
    os.chdir(HERE)
    from recognizer import Recognizer
    print(build_for_profile(os.path.abspath(a.profile), Recognizer(weights=a.weights)))


if __name__ == "__main__":
    main()
