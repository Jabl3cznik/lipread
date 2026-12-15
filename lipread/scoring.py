"""Scoring helpers shared by the app (recognizer.py) and the benchmark tools.

All scores are log-probabilities (higher = better). A "take" is one recording of
an utterance; most functions accept several takes of the same utterance and add
up their evidence (multi-take fusion).
"""
import torch


def ctc_scores(lp, token_lists):
    """CTC log-likelihood of many token sequences for one clip.
    lp: (T, V) CTC log-probs. Gathers only the needed columns, so 100k short
    sequences take about a second."""
    B, L = len(token_lists), max(max(len(t) for t in token_lists), 1)
    S = 2 * L + 1
    ext = torch.zeros(B, S, dtype=torch.long)  # blank (0) between tokens
    lens = torch.tensor([2 * max(len(t), 1) + 1 for t in token_lists])
    for i, t in enumerate(token_lists):
        t = t or [1]
        ext[i, 1:2 * len(t):2] = torch.tensor(t, dtype=torch.long)
    em = lp[:, ext]  # T,B,S
    skip = torch.zeros(B, S, dtype=torch.bool)
    skip[:, 2:] = (ext[:, 2:] != 0) & (ext[:, 2:] != ext[:, :-2])
    neg = torch.tensor(-1e30)
    a = torch.full((B, S), -1e30)
    a[:, 0] = em[0, :, 0]
    a[:, 1] = em[0, :, 1]
    for t in range(1, lp.size(0)):
        a1 = torch.cat([torch.full((B, 1), -1e30), a[:, :-1]], 1)
        a2 = torch.where(skip, torch.cat([torch.full((B, 2), -1e30), a[:, :-2]], 1), neg)
        a = torch.logsumexp(torch.stack([a, a1, a2]), 0) + em[t]
    last = a.gather(1, (lens - 1).unsqueeze(1)).squeeze(1)
    prev = a.gather(1, (lens - 2).unsqueeze(1)).squeeze(1)
    return torch.logaddexp(last, prev)


@torch.no_grad()
def decoder_scores(model, enc, token_lists, batch=256):
    """Attention-decoder log-probability of each complete token sequence (with <eos>)."""
    from espnet.nets.pytorch_backend.transformer.mask import target_mask
    eos = model.odim - 1
    if enc.dim() == 2:
        enc = enc.unsqueeze(0)
    out = []
    for s in range(0, len(token_lists), batch):
        chunk = [t or [1] for t in token_lists[s:s + batch]]
        B, L = len(chunk), max(len(t) for t in chunk) + 1
        ys = torch.full((B, L), eos, dtype=torch.long)
        tgt = torch.full((B, L), -1, dtype=torch.long)
        for i, t in enumerate(chunk):
            ys[i, 1:len(t) + 1] = torch.tensor(t, dtype=torch.long)
            tgt[i, :len(t)] = torch.tensor(t, dtype=torch.long)
            tgt[i, len(t)] = eos
        pred, _ = model.decoder(ys, target_mask(ys, -1), enc.expand(B, -1, -1), None)
        lp = torch.log_softmax(pred, -1).gather(-1, tgt.clamp(min=0).unsqueeze(-1)).squeeze(-1)
        out += (lp * (tgt >= 0)).sum(1).tolist()
    return out


@torch.no_grad()
def lm_scores(lm, token_lists, eos, batch=256):
    """Language-model log-probability of each complete token sequence."""
    out = []
    for s in range(0, len(token_lists), batch):
        chunk = [t or [1] for t in token_lists[s:s + batch]]
        B, L = len(chunk), max(len(t) for t in chunk) + 1
        x = torch.zeros(B, L, dtype=torch.long)
        tgt = torch.full((B, L), -1, dtype=torch.long)
        for i, t in enumerate(chunk):
            x[i, 0] = eos
            x[i, 1:len(t) + 1] = torch.tensor(t, dtype=torch.long)
            tgt[i, :len(t)] = torch.tensor(t, dtype=torch.long)
            tgt[i, len(t)] = eos
        h, _ = lm.encoder(lm.embed(x), lm._target_mask(x))
        lp = torch.log_softmax(lm.decoder(h), -1).gather(-1, tgt.clamp(min=0).unsqueeze(-1)).squeeze(-1)
        out += (lp * (tgt >= 0)).sum(1).tolist()
    return out


@torch.no_grad()
def video_scores(model, encs, token_lists, ctc_weight=0.1):
    """(1-c)*decoder + c*CTC, added up over all takes in `encs`."""
    tot = [0.0] * len(token_lists)
    for enc in encs:
        enc2 = enc if enc.dim() == 2 else enc[0]
        dec = decoder_scores(model, enc2, token_lists)
        ctc = ctc_scores(model.ctc.log_softmax(enc2.unsqueeze(0))[0], token_lists).tolist()
        tot = [t + (1 - ctc_weight) * a + ctc_weight * b for t, a, b in zip(tot, dec, ctc)]
    return tot


@torch.no_grad()
def template_decode(model, tok, encs, slots, k=20, ctc_weight=0.1):
    """Best sentence of the form <slot 1> <slot 2> ..., each slot a list of options.
    Slot-by-slot beam search on the decoder score of the prefix (summed over takes),
    then full rescoring of the final candidates. Returns (text, video score)."""
    from espnet.nets.pytorch_backend.transformer.mask import target_mask
    eos = model.odim - 1
    encs = [e.unsqueeze(0) if e.dim() == 2 else e for e in encs]
    beams = [""]
    for opts in slots:
        cand = list(dict.fromkeys((b + " " + o).strip() for b in beams for o in opts))
        toks = [tok(c) for c in cand]
        keep = [i for i, t in enumerate(toks) if t]
        cand, toks = [cand[i] for i in keep], [toks[i] for i in keep]
        B, L = len(cand), max(len(t) for t in toks)
        ys = torch.full((B, L), eos, dtype=torch.long)
        for i, t in enumerate(toks):
            ys[i, 1:len(t)] = torch.tensor(t[:-1], dtype=torch.long)
        sc = torch.zeros(B)
        for enc in encs:
            pred, _ = model.decoder(ys, target_mask(ys, -1), enc.expand(B, -1, -1), None)
            lp = torch.log_softmax(pred, -1)
            for i, t in enumerate(toks):
                sc[i] += lp[i, torch.arange(len(t)), torch.tensor(t)].sum()
        beams = [cand[i] for i in torch.argsort(-sc)[:k].tolist()]
    vs = video_scores(model, encs, [tok(b) for b in beams], ctc_weight)
    best = max(range(len(beams)), key=vs.__getitem__)
    return beams[best], vs[best]


def parse_template(line):
    """'{call|text} {Anna|Tom} now' -> [['call', 'text'], ['Anna', 'Tom'], ['now']]"""
    import re
    slots = []
    for m in re.finditer(r"\{([^}]*)\}|([^\s{}]+)", line):
        if m.group(1) is not None:
            slots.append([o.strip() for o in m.group(1).split("|") if o.strip()])
        else:
            slots.append([m.group(2)])
    return [s for s in slots if s]


from espnet.nets.scorer_interface import BatchScorerInterface  # noqa: E402


class InitialsScorer(BatchScorerInterface):
    """Beam-search rule: the sentence must have one word per typed letter, each word
    starting with its letter ('?' = any letter). Scores 0 for allowed next tokens and a
    large negative number for the others, so only fitting sentences survive the search.
    Used with espnet's BatchBeamSearch as a full scorer (weight 1)."""

    BIG = 1e4

    def __init__(self, token_list, eos):
        self.n = len(token_list)
        self.eos = eos
        self.first = []   # first letter of tokens that start a word ('' for others)
        self.cont = torch.zeros(self.n, dtype=torch.bool)   # tokens that continue a word
        self.space = -1   # the token that is only a word boundary
        for i, t in enumerate(token_list):
            if t == "▁":
                self.space = i
                self.first.append("")
            elif t.startswith("▁"):
                self.first.append(t[1].upper())
            else:
                self.first.append("")
                if i not in (0, eos) and not t.startswith("<"):
                    self.cont[i] = True
        self.starts = torch.tensor([f != "" for f in self.first])
        self.cont_first = [t[0].upper() if self.cont[i] else "" for i, t in enumerate(token_list)]
        self.set("")

    def set(self, letters):
        """letters: e.g. 'cyhmp' for 'can you help me please'."""
        self.letters = [c.upper() for c in letters if not c.isspace()]
        m = len(self.letters)
        neg = torch.full((self.n,), -self.BIG)

        def match(firsts, c):
            return torch.tensor([f != "" and (c == "?" or f == c) for f in firsts])

        self.normal, self.pending = [], []
        for j in range(m + 1):
            row = neg.clone()
            if j < m:
                row[match(self.first, self.letters[j])] = 0.0
                if self.space >= 0:
                    row[self.space] = 0.0
            if j >= 1:
                row[self.cont] = 0.0
            if j == m:
                row[self.eos] = 0.0
            self.normal.append(row)
            prow = neg.clone()  # right after a bare word boundary: the word's first letter
            if j >= 1:
                prow[match(self.cont_first, self.letters[j - 1])] = 0.0
            self.pending.append(prow)
        self.normal, self.pending = torch.stack(self.normal), torch.stack(self.pending)

    # espnet scorer interface
    def init_state(self, x):
        return None

    def select_state(self, state, i, new_id=None):
        return None

    def final_score(self, state):
        return 0.0

    def batch_init_state(self, x):
        return None

    def score(self, y, state, x):
        s, _ = self.batch_score(y.unsqueeze(0), [state], x.unsqueeze(0))
        return s[0], None

    def batch_score(self, ys, states, xs):
        body = ys[:, 1:]  # without <sos>
        k = (self.starts[body] | (body == self.space)).sum(1).clamp(max=len(self.letters))
        pend = (body[:, -1] == self.space) if body.shape[1] else torch.zeros(len(ys), dtype=torch.bool)
        out = torch.where(pend.unsqueeze(1), self.pending[k], self.normal[k])
        return out.to(xs.dtype), None


def dtw_distance(a, b):
    """Mean cosine distance along the best time alignment of two encoder outputs
    (Ta x D and Tb x D, rows normalised to length 1)."""
    import numpy as np
    c = 1.0 - a @ b.T
    Ta, Tb = c.shape
    D = np.full((Ta + 1, Tb + 1), np.inf)
    L = np.zeros((Ta + 1, Tb + 1))
    D[0, 0] = 0.0
    for i in range(1, Ta + 1):
        for j in range(1, Tb + 1):
            d, l = min((D[i - 1, j - 1], L[i - 1, j - 1]), (D[i - 1, j], L[i - 1, j]), (D[i, j - 1], L[i, j - 1]))
            D[i, j] = c[i - 1, j - 1] + d
            L[i, j] = l + 1
    return D[Ta, Tb] / L[Ta, Tb]
