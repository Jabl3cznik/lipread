"""Vectorized beam search: the same search as espnet's BatchBeamSearch, without its
per-hypothesis Python loops.

espnet's BatchBeamSearch scores the 40 hypotheses of a step in one batch, but then splits
every state into 40 per-hypothesis pieces (6 decoder layers, 16 language-model layers and
the CTC state), builds 40 Hypothesis objects with dictionaries of scores, and stacks the
pieces back together for the next step; the CTC prefix scorer also loops over the 40
hypotheses three times per step. Here every state stays one batched tensor and the
surviving hypotheses are picked with one index per state, and the CTC loops are scatter /
gather operations. The arithmetic is the same, in the same order (the same rows in the
same order go into every matrix product, and the scores are added up in the same order),
so the 40-best lists are bit-identical (tools/bench/fast_check.py).

Includes fast_decoding's exact early stop. Used for scorers of known kinds (the
transformer decoder and language model, CTC with pre-beam, stateless rules such as the F8
letters); any other set-up falls back to the original search.

Two more changes on top, on by default, that change scores slightly:
* key / value cache in the decoder and language model (LIPREAD_KV=0 turns it off; see
  _decoder_kv_step): the 8-bit layers pick their scale from the rows they get, and with
  the cache they get only the newest position (score differences up to ~0.4);
* the CTC forward recursion as a scan instead of a loop over frames (LIPREAD_CTC_SCAN=0;
  see _ctc_forward_scan; relative difference 2e-7).
60 webcam clips + 20 F10 pairs (tools/bench/turbo.py), search seconds per reading on 4 CPU
cores: espnet's search 1.29, vectorized 1.16 (40-best lists bit-identical), + key / value
cache 0.99, + CTC scan 0.89; words wrong 33.5% (F10 3.7%) in all four, 57 of 60 texts and
20 of 20 F10 texts the same as before.
"""
import logging
import os

import torch

# CTC forward recursion as a scan instead of a loop over frames (see _ctc_forward_scan)
CTC_SCAN = os.environ.get("LIPREAD_CTC_SCAN", "1") != "0"

from espnet.nets.beam_search import Hypothesis
from espnet.nets.e2e_asr_common import end_detect
from espnet.nets.pytorch_backend.transformer.mask import subsequent_mask


def _kind(scorer):
    from espnet.nets.pytorch_backend.lm.transformer import TransformerLM
    from espnet.nets.pytorch_backend.transformer.decoder import Decoder
    from espnet.nets.scorers.ctc import CTCPrefixScorer
    if isinstance(scorer, Decoder):
        return "decoder"
    if isinstance(scorer, TransformerLM):
        return "lm"
    if isinstance(scorer, CTCPrefixScorer):
        return "ctc"
    if type(scorer).__name__ in ("InitialsScorer", "LengthBonus"):
        return "stateless"
    return None


def supported(bs):
    kinds = {k: _kind(s) for k, s in bs.scorers.items()}
    if any(v is None for v in kinds.values()):
        return False
    if any(kinds[k] != "ctc" for k in bs.part_scorers):
        return False
    if bs.part_scorers and not bs.do_pre_beam:
        return False
    return True


# -- full scorers ----------------------------------------------------------------------
def _score_full(kind, d, yseq, state, xs):
    """As d.batch_score(yseq, states, xs), with the state as one batched object."""
    if kind == "decoder_kv":
        return _decoder_kv_step(d, yseq, xs, state)
    if kind == "lm_kv":
        return _lm_kv_step(d, yseq, state)
    if kind == "decoder":
        mask = subsequent_mask(yseq.size(-1), device=xs.device).unsqueeze(0)
        return d.forward_one_step(yseq, mask, xs, cache=state)
    if kind == "lm":
        emb = d.embed(yseq)
        if d.embed_drop is not None:
            emb = d.embed_drop(emb)
        h, _, cache = d.encoder.forward_one_step(emb, d._target_mask(yseq), cache=state)
        return d.decoder(h[:, -1]).log_softmax(dim=-1), cache
    s, _ = d.batch_score(yseq, [None] * len(yseq), xs)
    return s, None


def _select_full(kind, state, idx):
    if state is None:
        return None
    if kind in ("decoder_kv", "lm_kv"):
        return [(k[idx], v[idx]) for k, v in state]
    return [c[idx] for c in state]


# -- key / value cache -------------------------------------------------------------------
# espnet's cache keeps each layer's *output* for the whole prefix, so at every step every
# layer recomputes its attention keys and values for every earlier token of every
# hypothesis (6 decoder + 16 language-model layers, 40 hypotheses): work that grows with
# the square of the sentence length. Here each layer keeps its keys and values and
# computes them only for the new token. Only the new token goes through the layers, so
# the per-token arithmetic is the same, but the 8-bit layers pick their scale from a
# smaller batch (the new tokens instead of the whole prefix), so the scores differ in
# the last digits: checked for words wrong (tools/bench/turbo.py), not bit-identical.
def _embed_last(seq, tok, pos):
    """seq: Sequential(..., PositionalEncoding) applied to the last token only, at position pos.
    (The language model has no positional encoding: an empty Sequential, position-free.)"""
    mods = list(seq)
    pe = mods[-1]
    x = tok
    for m in mods[:-1]:
        x = m(x)
    if not hasattr(pe, "xscale"):
        return pe(x)
    if pe.pe is None or pe.pe.size(1) <= pos:
        pe.extend_pe(torch.empty(1, pos + 1, device=x.device, dtype=x.dtype))
    return pe.dropout(x * pe.xscale + pe.pe[:, pos:pos + 1].to(dtype=x.dtype))


def _self_attn_step(att, x, cache):
    """MultiHeadedAttention.forward for the newest position only (its causal mask row is
    all ones), with the earlier positions' keys and values from the cache."""
    n = x.size(0)
    q = att.linear_q(x).view(n, -1, att.h, att.d_k).transpose(1, 2)
    k = att.linear_k(x).view(n, -1, att.h, att.d_k).transpose(1, 2)
    v = att.linear_v(x).view(n, -1, att.h, att.d_k).transpose(1, 2)
    if cache is not None:
        k = torch.cat((cache[0], k), dim=2)
        v = torch.cat((cache[1], v), dim=2)
    scores = torch.matmul(q, k.transpose(-2, -1)) / (att.d_k ** 0.5)
    return att.forward_attention(v, scores, None), (k, v)


def _decoder_kv_step(dec, ys, memory, cache):
    """Decoder.forward_one_step (pre-norm layers, no concat) with a key / value cache."""
    x = _embed_last(dec.embed, ys[:, -1:], ys.size(1) - 1)
    cache = cache or [None] * len(dec.decoders)
    new = []
    for layer, c in zip(dec.decoders, cache):
        a, kv = _self_attn_step(layer.self_attn, layer.norm1(x), c)
        x = x + layer.dropout(a)
        x = x + layer.dropout(layer.src_attn(layer.norm2(x), memory, memory, None))
        x = x + layer.dropout(layer.feed_forward(layer.norm3(x)))
        new.append(kv)
    y = dec.after_norm(x[:, -1])
    return torch.log_softmax(dec.output_layer(y), dim=-1), new


def _lm_kv_step(lm, ys, cache):
    """TransformerLM.batch_score (pre-norm encoder layers) with a key / value cache."""
    emb = lm.embed(ys[:, -1:])
    if lm.embed_drop is not None:
        emb = lm.embed_drop(emb)
    enc = lm.encoder
    x = _embed_last(enc.embed, emb, ys.size(1) - 1)
    cache = cache or [None] * len(enc.encoders)
    new = []
    for layer, c in zip(enc.encoders, cache):
        a, kv = _self_attn_step(layer.self_attn, layer.norm_mha(x), c)
        x = x + layer.dropout(a)
        x = x + layer.ff_scale * layer.dropout(layer.feed_forward(layer.norm_ff(x)))
        new.append(kv)
    if enc.normalize_before:
        x = enc.after_norm(x)
    return lm.decoder(x[:, -1]).log_softmax(dim=-1), new


def _kv_ok(kind, d):
    """The cached step above covers these layer set-ups only."""
    if kind == "decoder":
        return d.normalize_before and all(l.normalize_before and not l.concat_after for l in d.decoders) \
            and d.output_layer is not None
    if kind == "lm":
        return all(l.normalize_before and not l.concat_after and not l.macaron_style and l.conv_module is None
                   for l in d.encoder.encoders)
    return False


# -- CTC prefix scorer -------------------------------------------------------------------
def _ctc_score(impl, yseq, state, scoring_ids):
    """espnet CTCPrefixScoreTH.__call__ (margin 0, with pre-beam ids), loops over the
    hypotheses replaced by scatter / gather: the same values in the same places."""
    output_length = yseq.size(1) - 1  # ignore sos
    last_ids = yseq[:, -1]
    n_bh = yseq.size(0)
    n_hyps = n_bh // impl.batch
    snum = scoring_ids.size(-1)
    impl.scoring_num = snum
    T, dt, dev, zero = impl.input_length, impl.dtype, impl.device, impl.logzero
    if state is None:
        r_prev = torch.full((T, 2, impl.batch, n_hyps), zero, dtype=dt, device=dev)
        r_prev[:, 1] = torch.cumsum(impl.x[0, :, :, impl.blank], 0).unsqueeze(2)
        r_prev = r_prev.view(-1, 2, n_bh)
        s_prev = 0.0
    else:
        r_prev, s_prev, _, _ = state
    rows = torch.arange(n_bh, device=dev)
    scoring_idmap = torch.full((n_bh, impl.odim), -1, dtype=torch.long, device=dev)
    scoring_idmap[rows.view(-1, 1), scoring_ids] = torch.arange(snum, device=dev)
    scoring_idx = (scoring_ids + impl.idx_bo.repeat(1, n_hyps).view(-1, 1)).view(-1)
    x_ = torch.index_select(impl.x.view(2, -1, impl.batch * impl.odim), 2, scoring_idx).view(2, -1, n_bh, snum)

    r = torch.full((T, 2, n_bh, snum), zero, dtype=dt, device=dev)
    if output_length == 0:
        r[0, 0] = x_[0, 0]
    r_sum = torch.logsumexp(r_prev, 1)
    log_phi = r_sum.unsqueeze(2).repeat(1, 1, snum)
    pos = scoring_idmap[rows, last_ids]
    ok = pos >= 0
    if bool(ok.any()):
        sel = rows[ok]
        log_phi[:, sel, pos[ok]] = r_prev[:, 1, sel]

    start, end = max(output_length, 1), T
    if CTC_SCAN and end > start:
        _ctc_forward_scan(r, log_phi, x_, start, end)
    for t in range(start, end) if not CTC_SCAN else ():
        rp = r[t - 1]
        rr = torch.stack([rp[0], log_phi[t - 1], rp[0], rp[1]]).view(2, 2, n_bh, snum)
        r[t] = torch.logsumexp(rr, 1) + x_[:, t]

    log_phi_x = torch.cat((log_phi[0].unsqueeze(0), log_phi[:-1]), dim=0) + x_[0]
    log_psi = torch.full((n_bh, impl.odim), zero, dtype=dt, device=dev)
    log_psi_ = torch.logsumexp(torch.cat((log_phi_x[start:end], r[start - 1, 0].unsqueeze(0)), dim=0), dim=0)
    log_psi.scatter_(1, scoring_ids, log_psi_)
    log_psi[:, impl.eos] = r_sum[impl.end_frames.to(dev)[rows // n_hyps], rows]
    log_psi[:, impl.blank] = zero
    return log_psi - s_prev, (r, log_psi, 0, 0, scoring_idmap)


def _ctc_forward_scan(r, log_phi, x_, start, end):
    """The CTC forward recursion of frames start .. end-1, in place, without a loop over frames:
        r[t, 0] = logaddexp(r[t-1, 0], log_phi[t-1]) + x_[0, t]     (label)
        r[t, 1] = logaddexp(r[t-1, 0], r[t-1, 1]) + x_[1, t]        (blank)
    Each is a linear recursion in log space: with C the running sum of x_ from `start`,
    r[t] = C[t] + logcumsumexp(terms), computed in float64 (then rounded to float32), so it
    matches the frame-by-frame loop to about 1e-6 instead of bit for bit."""
    d = torch.float64
    phi = log_phi[start - 1:end - 1].to(d)              # (m, n, s)
    x0, x1 = x_[0, start:end].to(d), x_[1, start:end].to(d)
    c0, c1 = torch.cumsum(x0, 0), torch.cumsum(x1, 0)
    prev_n, prev_b = r[start - 1, 0].to(d), r[start - 1, 1].to(d)
    z = torch.empty_like(phi)
    z[0] = torch.logaddexp(prev_n, phi[0])
    z[1:] = phi[1:] - c0[:-1]
    rn = c0 + torch.logcumsumexp(z, 0)
    zb = torch.empty_like(phi)
    zb[0] = torch.logaddexp(prev_n, prev_b)
    zb[1:] = rn[:-1] - c1[:-1]
    rb = c1 + torch.logcumsumexp(zb, 0)
    r[start:end, 0] = rn.to(r.dtype)
    r[start:end, 1] = rb.to(r.dtype)


def _ctc_select(impl, full_state, prev, tok):
    """CTCPrefixScorer.select_state for many hypotheses at once, stacked as
    CTCPrefixScorer.batch_score_partial stacks them."""
    r, log_psi, f_min, f_max, idmap = full_state
    s = log_psi[prev, tok]
    return (r[:, :, prev, idmap[prev, tok]], s.unsqueeze(1).expand(-1, log_psi.size(1)).contiguous(), f_min, f_max)


# -- the search --------------------------------------------------------------------------
def forward(self, x, maxlenratio=0.0, minlenratio=0.0):
    """BatchBeamSearch.forward (with fast_decoding's exact stop), vectorized."""
    if maxlenratio == 0:
        maxlen = x.shape[0]
    elif maxlenratio < 0:
        maxlen = -1 * int(maxlenratio)
    else:
        maxlen = max(1, int(maxlenratio * x.size(0)))
    kinds = {k: _kind(s) for k, s in self.scorers.items()}
    if getattr(self, "_kv_cache", False):
        kinds = {k: (v + "_kv" if _kv_ok(v, self.scorers[k]) else v) for k, v in kinds.items()}
    keep = getattr(self, "_exact_nbest", None)
    eos, V, beam = self.eos, self.n_vocab, self.beam_size
    dev = x.device

    states = {}
    for k, d in self.scorers.items():
        if kinds[k] == "ctc":
            d.batch_init_state(x)  # sets d.impl
        states[k] = None
    yseq = torch.tensor([[self.sos]], device=dev)
    score = torch.zeros(1, dtype=x.dtype, device=dev)
    acc = {k: torch.zeros(1, dtype=x.dtype, device=dev) for k in self.scorers}

    ended, ended_info = [], []
    self.steps_run = 0
    for i in range(maxlen):
        n = yseq.size(0)
        xs = x.expand(n, *x.shape)
        ws = torch.zeros(n, V, dtype=x.dtype, device=dev)
        full_sc, new_full, part_sc, new_part = {}, {}, {}, {}
        for k in self.full_scorers:
            full_sc[k], new_full[k] = _score_full(kinds[k], self.full_scorers[k], yseq, states[k], xs)
            ws += self.weights[k] * full_sc[k]
        if self.part_scorers:
            pre = ws if self.pre_beam_score_key == "full" else full_sc[self.pre_beam_score_key]
            part_ids = torch.topk(pre, self.pre_beam_size, dim=-1)[1]
            for k, d in self.part_scorers.items():
                part_sc[k], new_part[k] = _ctc_score(d.impl, yseq, states[k], part_ids)
                ws += self.weights[k] * part_sc[k]
        ws += score.to(dtype=x.dtype, device=dev).unsqueeze(1)

        top = ws.view(-1).topk(beam)[1]
        prev = torch.div(top, V, rounding_mode="trunc")
        tok = top % V
        new_score = ws[prev, tok]
        new_acc = {k: acc[k][prev] + v[prev, tok] for k, v in list(full_sc.items()) + list(part_sc.items())}
        new_yseq = torch.cat((yseq[prev], tok.unsqueeze(1)), dim=1)
        if i == maxlen - 1:  # add eos in the final loop so that some hypotheses end
            logging.info("adding <eos> in the last position in the loop")
            new_yseq = torch.cat((new_yseq, torch.full((len(top), 1), eos, dtype=torch.int64, device=dev)), 1)

        is_eos = new_yseq[:, -1] == eos
        for b in torch.nonzero(is_eos, as_tuple=False).view(-1).tolist():
            h = Hypothesis(yseq=new_yseq[b], score=new_score[b], scores={k: v[b] for k, v in new_acc.items()},
                           states={})
            ended.append(h)
            ended_info.append({"yseq": h.yseq.tolist(), "score": float(h.score)})
        left = torch.nonzero(~is_eos, as_tuple=False).view(-1)
        sel_prev, sel_tok = prev[left], tok[left]
        for k in self.full_scorers:
            states[k] = _select_full(kinds[k], new_full[k], sel_prev)
        for k, d in self.part_scorers.items():
            states[k] = _ctc_select(d.impl, new_part[k], sel_prev, sel_tok)
        yseq, score = new_yseq[left], new_score[left]
        acc = {k: v[left] for k, v in new_acc.items()}

        self.steps_run = i + 1
        if maxlenratio == 0.0 and end_detect(ended_info, i):
            break
        if len(left) == 0:
            break
        if keep and len(ended) >= keep:
            nth = sorted((e["score"] for e in ended_info), reverse=True)[keep - 1]
            if nth >= float(score.max()):
                self.stopped_early = getattr(self, "stopped_early", 0) + 1
                break
    nbest = sorted(ended, key=lambda h: h.score, reverse=True)
    if len(nbest) == 0:
        logging.warning("no N-best results, searching again with a smaller minlenratio")
        return [] if minlenratio < 0.1 else self.forward(x, maxlenratio, max(0.0, minlenratio - 0.1))
    return nbest


def install(beam_search, kv_cache=False):
    """Use the vectorized search on this BatchBeamSearch when its scorers allow it.
    kv_cache: keep attention keys / values instead of layer outputs (see above)."""
    import types
    if not supported(beam_search):
        return False
    beam_search._kv_cache = kv_cache
    beam_search.forward = types.MethodType(forward, beam_search)
    return True
