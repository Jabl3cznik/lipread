"""Conversation-style language model: does chat-style text help the lip reader guess?

  python tools/bench/convo_lm.py text <utterances.tsv> <out.txt>
  python tools/bench/convo_lm.py score <lm.pth|base> <out.json> <nbest.json>...
  python tools/bench/convo_lm.py eval <base_scores.json> <new_scores.json> <nbest.json>...

text:  sentences from everyday conversations (DailyDialog, BlendedSkillTalk,
       EmpatheticDialogues; utterances.tsv = "T|V <tab> utterance"), split into
       sentences, 2-20 words, no digits, de-duplicated - and with every sentence of
       our own recordings (data/ds/webcam/*.txt) removed, so the test is fair.
       Tune with:  python tools/tune_lm.py <out.txt> <lm.pth> --steps N
score: language-model score of every candidate in the n-best lists (40 best guesses
       of each clip from tools/bench/decode.py), with the original model ("base") or
       a tuned one.
eval:  re-rank each n-best list: 0.9*decoder + 0.1*CTC + 0.3*LM, LM = the original,
       the conversation model, or a mix (1-m)*original + m*conversation; m chosen
       leaving one person out (p1+p2 = person A, p3 = person B).
"""
import glob
import json
import os
import re
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))
os.chdir(ROOT)
from lib import norm, edit_distance  # noqa: E402


def own_sentences():
    return {" ".join(norm(open(p, encoding="utf-8").read())) for p in glob.glob("data/ds/webcam/*.txt")}


def cmd_text(src, out):
    own = own_sentences()
    seen, keep, dropped, found = set(), [], 0, set()
    for line in open(src, encoding="utf-8"):
        _, u = line.rstrip("\n").split("\t", 1)
        u = re.sub(r"\s+([,.!?;:])", r"\1", u)            # "word ," -> "word,"
        u = re.sub(r"([a-z])([.!?])([A-Z])", r"\1\2 \3", u)  # "right.But" -> "right. But"
        u = u.replace("’", "'").replace(" ' ", "'")
        for s in re.split(r"(?<=[.!?])\s+", u):
            if re.search(r"[0-9_@#/\\*=<>\[\]{}|~^$%&+]", s):
                continue
            n = " ".join(norm(s))
            w = n.split()
            if not 2 <= len(w) <= 20 or n in seen:
                continue
            seen.add(n)
            if n in own:
                dropped += 1
                found.add(n)
                continue
            keep.append(s.strip())
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(keep) + "\n")
    print(f"{len(keep)} sentences -> {out}; {dropped} of our own test sentences were in the text"
          f" and are removed ({len(found)} of {len(own)} different ones)")
    for n in sorted(found)[:40]:
        print("   in the text:", n)


def load_lm(path):
    import tune_lm
    lm, _ = tune_lm.load_lm()
    if path != "base":
        lm.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return lm.eval()


def cmd_score(path, out, nbests):
    from lipread import scoring
    import tune_lm
    torch.set_num_threads(int(os.environ.get("BENCH_THREADS", 2)))
    tok = tune_lm.make_tokenizer("benchmarks/spm/unigram5000.model")
    lm = load_lm(path)
    eos = 5048
    texts = sorted({h["text"] for f in nbests for c in json.load(open(f)).values() for h in c["nbest"]})
    res = json.load(open(out)) if os.path.exists(out) else {}
    todo = [t for t in texts if t not in res]
    with torch.no_grad():
        for i in range(0, len(todo), 512):
            chunk = todo[i:i + 512]
            for t, s in zip(chunk, scoring.lm_scores(lm, [tok(t) or [1] for t in chunk], eos)):
                res[t] = s
            print(f"  {min(i + 512, len(todo))}/{len(todo)}", flush=True)
    json.dump(res, open(out, "w"))
    print(f"{len(res)} scores -> {out}")


def wer_of(clips, base, new, m, lmw=0.3):
    e = n = 0
    for c in clips.values():
        best = max(c["nbest"], key=lambda h: 0.9 * h["decoder"] + 0.1 * h["ctc"]
                   + lmw * ((1 - m) * base[h["text"]] + m * new[h["text"]]))
        ref = norm(c["ref"])
        e += edit_distance(ref, norm(best["text"]))
        n += len(ref)
    return e, n


def cmd_eval(base_p, new_p, nbests):
    base, new = json.load(open(base_p)), json.load(open(new_p))
    ms = [0, 0.25, 0.5, 0.75, 1.0]
    for f in nbests:
        clips = json.load(open(f))
        # check: the stored LM score is the original model's
        d = [abs(h["lm"] - base[h["text"]]) for c in clips.values() for h in c["nbest"][:3]]
        groups = {"A": {k: v for k, v in clips.items() if not k.startswith("p3")},
                  "B": {k: v for k, v in clips.items() if k.startswith("p3")}}
        print(f"{os.path.basename(f)} ({len(clips)} clips; stored LM vs re-scored: max diff {max(d):.3f})")
        print("   mix m:      " + "  ".join(f"{m:>5}" for m in ms) + "   leave-one-person-out")
        loo_e = loo_n = 0
        for g, cl in groups.items():
            if not cl:
                continue
            row = [wer_of(cl, base, new, m) for m in ms]
            other = groups["B" if g == "A" else "A"]
            if other:
                om = ms[int(np.argmin([wer_of(other, base, new, m)[0] / max(1, wer_of(other, base, new, m)[1]) for m in ms]))]
            else:
                om = 0.5
            e, n = wer_of(cl, base, new, om)
            loo_e += e; loo_n += n
            print(f"   person {g}:  " + "  ".join(f"{100 * a / b:4.1f}%" for a, b in row) + f"   m={om}: {100 * e / n:.1f}%")
        print(f"   all, leave-one-person-out: {100 * loo_e / loo_n:.1f}%  (original LM: "
              f"{100 * sum(wer_of(clips, base, new, 0)[0:1]) / wer_of(clips, base, new, 0)[1]:.1f}%)")


if __name__ == "__main__":
    c = sys.argv[1]
    if c == "text":
        cmd_text(sys.argv[2], sys.argv[3])
    elif c == "score":
        cmd_score(sys.argv[2], sys.argv[3], sys.argv[4:])
    elif c == "eval":
        cmd_eval(sys.argv[2], sys.argv[3], sys.argv[4:])
