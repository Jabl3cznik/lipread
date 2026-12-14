"""Adapt the lip reader's language model to everyday sentences (or your own text).

The built-in language model learned from TED-talk-style text. People dictate
short everyday sentences, so teaching it that style makes good guesses rank
higher. Runs on a CPU.

python tools/tune_lm.py <sentences.txt> <out.pth> [--steps 2000] [--lr 3e-5]
sentences.txt: one sentence per line.
Use it in the app with:  --lm-weights out.pth
"""
import argparse
import os
import random
import re
import sys
import time

import torch

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
os.chdir(HERE)
torch.set_num_threads(int(os.environ.get("LM_THREADS", os.cpu_count() or 4)))

LM_DIR = "benchmarks/LRS3/language_models/lm_en_subword"


def load_lm():
    from espnet.asr.asr_utils import get_model_conf, torch_load
    from espnet.nets.lm_interface import dynamic_import_lm
    args = get_model_conf(f"{LM_DIR}/model.pth", f"{LM_DIR}/model.json")
    lm = dynamic_import_lm(getattr(args, "model_module", "default"), args.backend)(args.n_vocab, args)
    torch_load(f"{LM_DIR}/model.pth", lm)
    return lm, args.n_vocab


def make_tokenizer(spm_path):
    import sentencepiece as spm
    sp = spm.SentencePieceProcessor(model_file=spm_path)
    units = ["<blank>"] + [l.split()[0] for l in open("pipelines/tokens/unigram5000_units.txt").read().splitlines()] + ["<eos>"]
    idx = {u: i for i, u in enumerate(units)}
    return lambda t: [idx[p] for p in sp.encode(re.sub(r"[^A-Z0-9' ]+", " ", t.upper()).strip(), out_type=str) if p in idx]


def batches(seqs, eos, bs):
    for i in range(0, len(seqs), bs):
        chunk = seqs[i:i + bs]
        L = max(len(s) for s in chunk) + 1
        x = torch.zeros(len(chunk), L, dtype=torch.long)
        t = torch.zeros(len(chunk), L, dtype=torch.long)
        for j, s in enumerate(chunk):
            x[j, :len(s) + 1] = torch.tensor([eos] + s)
            t[j, :len(s) + 1] = torch.tensor(s + [eos])
        yield x, t


def perplexity(lm, seqs, eos):
    lm.eval()
    nll = n = 0.0
    with torch.no_grad():
        for x, t in batches(seqs, eos, 64):
            _, s, c = lm(x, t)
            nll += s.item(); n += c.item()
    return float(torch.exp(torch.tensor(nll / n)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sentences"); ap.add_argument("out")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--spm", default="benchmarks/spm/unigram5000.model")
    a = ap.parse_args()
    tok = make_tokenizer(a.spm)
    lm, n_vocab = load_lm()
    eos = n_vocab - 1
    lines = [l.strip() for l in open(a.sentences, encoding="utf-8") if l.strip()]
    random.Random(0).shuffle(lines)
    dev = [s for s in (tok(l) for l in lines[:500]) if s]
    need = a.steps * a.batch
    train = [s for s in (tok(l) for l in lines[500:500 + need]) if 0 < len(s) <= 40]
    print(f"train sentences: {len(train)}, dev: {len(dev)}")
    print(f"dev perplexity before: {perplexity(lm, dev, eos):.1f}", flush=True)
    opt = torch.optim.AdamW(lm.parameters(), lr=a.lr, weight_decay=0.0)
    lm.train()
    t0, step = time.time(), 0
    while step < a.steps:
        random.shuffle(train)
        for x, t in batches(train, eos, a.batch):
            loss, _, _ = lm(x, t)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(lm.parameters(), 1.0)
            opt.step(); step += 1
            if step % 250 == 0:
                print(f"step {step}  loss {loss.item():.3f}  ({time.time()-t0:.0f}s)", flush=True)
            if step >= a.steps:
                break
    print(f"dev perplexity after: {perplexity(lm, dev, eos):.1f}")
    torch.save(lm.state_dict(), a.out)
    print(f"saved {a.out}")


if __name__ == "__main__":
    main()
