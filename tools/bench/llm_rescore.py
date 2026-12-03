"""Re-rank the lip reader's n-best sentences with a general text model (local LLM).

  python tools/bench/llm_rescore.py score <nbest.json> <out.json> [--model Qwen/Qwen2.5-0.5B] [--topn 40]
  python tools/bench/llm_rescore.py eval  <nbest.json> <llm.json>

score: log-probability of every candidate sentence under the LLM (sentence-cased, ending in ".").
eval:  total = 0.9*decoder + 0.1*CTC + a*LM + b*LLM + c*words, weights chosen leaving
       one person out (p1+p2 = person A, p3 = person B) and tested on that person.
"""
import argparse
import itertools
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib import norm, edit_distance  # noqa: E402


def sentence(t):
    t = t.lower().strip()
    t = " ".join("I" if w == "i" else ("I" + w[1:] if w.startswith("i'") else w) for w in t.split())
    return (t[:1].upper() + t[1:] + ".") if t else "."


def score(nbest, out, model_name, topn):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.set_num_threads(4)
    tok = AutoTokenizer.from_pretrained(model_name)
    lm = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float32).eval()
    bos = tok.bos_token_id if tok.bos_token_id is not None else tok.eos_token_id
    d = json.load(open(nbest))
    res = json.load(open(out)) if os.path.exists(out) else {}
    for n, cid in enumerate(sorted(d)):
        if cid in res:
            continue
        texts = list(dict.fromkeys(h["text"] for h in d[cid]["nbest"][:topn]))
        ids = [[bos] + tok(sentence(t), add_special_tokens=False)["input_ids"] for t in texts]
        L = max(map(len, ids))
        x = torch.full((len(ids), L), tok.eos_token_id or 0)
        mask = torch.zeros(len(ids), L)
        for i, s in enumerate(ids):
            x[i, :len(s)] = torch.tensor(s)
            mask[i, :len(s)] = 1
        with torch.no_grad():
            lp = lm(input_ids=x, attention_mask=mask).logits.log_softmax(-1)
        tgt = lp[:, :-1].gather(-1, x[:, 1:, None])[..., 0] * mask[:, 1:]
        res[cid] = dict(zip(texts, tgt.sum(1).tolist()))
        if n % 20 == 0:
            print(f"[{n + 1}/{len(d)}] {cid}", flush=True)
            json.dump(res, open(out, "w"))
    json.dump(res, open(out, "w"))


def evaluate(nbest, llm_path, topn=40):
    d = json.load(open(nbest))
    llm = json.load(open(llm_path))
    ids = sorted(c for c in d if c in llm)
    data = []
    for cid in ids:
        hs = list({h["text"]: h for h in d[cid]["nbest"][:topn]}.values())
        ref = norm(d[cid]["ref"])
        F = np.array([[0.9 * h["decoder"] + 0.1 * h["ctc"], h["lm"], llm[cid][h["text"]], len(h["text"].split())]
                      for h in hs])
        E = np.array([edit_distance(ref, norm(h["text"])) for h in hs])
        data.append((cid, F, E, len(ref)))
    spk = np.array([c[:2].replace("p2", "p1") for c in ids])

    def wer(w, sel):
        e = n = 0
        for (cid, F, E, N), s in zip(data, sel):
            if s:
                e += E[int(np.argmax(F @ w))]
                n += N
        return e / n

    grids = {
        "beam ranking (decoder + CTC + 0.3 LM)": [np.array([1, 0.3, 0, 0])],
        "+ length bonus, LM weight tuned": [np.array([1, a, 0, c]) for a in (0, .1, .2, .3, .4, .5, .7) for c in (0, .5, 1, 2, 3)],
        "+ LLM": [np.array([1, a, b, c]) for a in (0, .1, .2, .3, .5) for b in (0, .1, .2, .3, .5, .7, 1, 1.5)
                  for c in (-1, 0, .5, 1, 2, 3)],
    }
    print(f"{len(ids)} clips")
    for name, grid in grids.items():
        e = n = 0
        chosen = []
        for p in ("p1", "p3"):
            train, test = spk != p, spk == p
            w = min(grid, key=lambda w: wer(w, train))
            chosen.append(w.tolist())
            N = sum(x[3] for x, s in zip(data, test) if s)
            e += wer(w, test) * N
            n += N
        oracle = sum(x[2].min() for x in data) / sum(x[3] for x in data)
        print(f"  {name}: WER {100 * e / n:.1f}%   weights (fit without A / without B): {chosen}")
    print(f"  oracle (best of the candidates): {100 * oracle:.1f}%")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("nbest")
    ap.add_argument("out")
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    ap.add_argument("--topn", type=int, default=40)
    x = ap.parse_args()
    if x.cmd == "score":
        score(x.nbest, x.out, x.model, x.topn)
    else:
        evaluate(x.nbest, x.out, x.topn)
