"""Faster sentence search, same results.

1. Decoder cross-attention: every search step the decoder looked at the video encoding
   through `linear_k(memory)` / `linear_v(memory)`, for each of the 40 hypotheses -
   40 identical copies (the encoding is expanded, not copied), recomputed at every step.
   Here they are computed once per reading and shared. The rest of the attention keeps
   the original operations in their original order, so the result is bit-identical (the
   8-bit layers after it pick their scale from the whole batch and would amplify any
   rounding difference; checked: 69/69 identical 40-best lists, tools/bench/fast_check.py).

2. Exact early stop: every score in the search (decoder and language-model
   log-probabilities, the CTC prefix probability, the F8 letters mask) only goes down
   as a hypothesis grows, and the length bonus is 0. So once N hypotheses have ended and
   the N-th best of them scores at least as high as the best one still running, nothing
   still running can enter the N best: the search stops there instead of running on
   until ESPnet's end detection (which still applies too).

Set LIPREAD_FAST=0 to turn both off (for comparisons).
"""
import logging
import math
import os
import types

import torch

ENABLED = os.environ.get("LIPREAD_FAST", "1") != "0"


# -- 1. shared keys / values of the encoding ---------------------------------------
def _src_attn_forward(self, query, key, value, mask, rtn_attn=False):
    same_rows = key is value and mask is None and not rtn_attn and (key.size(0) == 1 or key.stride(0) == 0)
    if not same_rows:
        return type(self).forward(self, query, key, value, mask, rtn_attn)
    # the cache holds a reference to the encoding, so its memory cannot be reused by
    # another tensor while the entry lives: the address identifies it
    sig = (key.untyped_storage().data_ptr(), key.storage_offset(), tuple(key.shape[1:]), tuple(key.stride()[1:]))
    c = self._kv_shared
    if c is None or c[0] != sig:
        one = key[:1]
        k = self.linear_k(one).view(1, -1, self.h, self.d_k).transpose(1, 2)    # (1, head, T, d_k)
        v = self.linear_v(one).view(1, -1, self.h, self.d_k).transpose(1, 2)
        c = self._kv_shared = (sig, key, k, v)
    _, _, k, v = c
    # the rest exactly as MultiHeadedAttention.forward (same operations in the same order,
    # so the 8-bit layers after it see bit-identical numbers)
    n = query.size(0)
    q = self.linear_q(query).view(n, -1, self.h, self.d_k).transpose(1, 2)
    k, v = k.expand(n, -1, -1, -1), v.expand(n, -1, -1, -1)
    scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_k)
    return self.forward_attention(v, scores, mask, rtn_attn)


def share_encoding_keys(decoder):
    for layer in decoder.decoders:
        att = layer.src_attn
        att._kv_shared = None
        att.forward = types.MethodType(_src_attn_forward, att)


def clear(decoder):
    """Drop the cached encoding (frees its memory between readings)."""
    for layer in decoder.decoders:
        if hasattr(layer.src_attn, "_kv_shared"):
            layer.src_attn._kv_shared = None


# -- 2. exact early stop -------------------------------------------------------------
def _forward(self, x, maxlenratio=0.0, minlenratio=0.0):
    """espnet.nets.beam_search.BeamSearch.forward with one more stop rule (see top)."""
    from espnet.nets.e2e_asr_common import end_detect
    if maxlenratio == 0:
        maxlen = x.shape[0]
    elif maxlenratio < 0:
        maxlen = -1 * int(maxlenratio)
    else:
        maxlen = max(1, int(maxlenratio * x.size(0)))
    running_hyps = self.init_hyp(x)
    ended_hyps = []
    keep = self._exact_nbest
    self.steps_run = 0
    for i in range(maxlen):
        best = self.search(running_hyps, x)
        running_hyps = self.post_process(i, maxlen, maxlenratio, best, ended_hyps)
        self.steps_run = i + 1
        if maxlenratio == 0.0 and end_detect([h.asdict() for h in ended_hyps], i):
            break
        if len(running_hyps) == 0:
            break
        if len(ended_hyps) >= keep:
            nth = sorted((float(h.score) for h in ended_hyps), reverse=True)[keep - 1]
            sc = getattr(running_hyps, "score", None)  # BatchHypothesis: a tensor; else a list of hypotheses
            top = float(sc.max()) if torch.is_tensor(sc) else max(float(h.score) for h in running_hyps)
            if nth >= top:
                self.stopped_early = getattr(self, "stopped_early", 0) + 1
                break
    nbest_hyps = sorted(ended_hyps, key=lambda h: h.score, reverse=True)
    if len(nbest_hyps) == 0:
        logging.warning("no N-best results, searching again with a smaller minlenratio")
        return [] if minlenratio < 0.1 else self.forward(x, maxlenratio, max(0.0, minlenratio - 0.1))
    return nbest_hyps


def exact_stop(beam_search, nbest=40):
    """nbest: how many of the best hypotheses are used (the app uses the 40 best)."""
    beam_search._exact_nbest = nbest
    beam_search.forward = types.MethodType(_forward, beam_search)


def install(decoder, beam_search, nbest=40):
    if not ENABLED:
        return False
    if os.environ.get("LIPREAD_FAST_KV", "1") != "0":
        share_encoding_keys(decoder)
    if beam_search is not None and os.environ.get("LIPREAD_FAST_STOP", "1") != "0":
        exact_stop(beam_search, nbest)
        vectorize(beam_search)
    return True


def vectorize(beam_search):
    """The vectorized search (fast_search.py: same results, no per-hypothesis Python
    loops), with the exact stop set up above. LIPREAD_VSEARCH=0 turns it off."""
    if os.environ.get("LIPREAD_VSEARCH", "1") == "0":
        return False
    from lipread import fast_search
    return fast_search.install(beam_search, kv_cache=os.environ.get("LIPREAD_KV", "1") != "0")
