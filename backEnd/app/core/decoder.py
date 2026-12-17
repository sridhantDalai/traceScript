"""CTC decoding: greedy, prefix beam search, and (separately) lexicon scoring.

Visual evidence and linguistic knowledge are kept apart on purpose:
  * ``greedy`` / ``beam_search`` use only the model's per-frame posteriors.
  * ``lexicon_scores`` ranks words from a user-supplied lexicon by their exact
    CTC likelihood under the same posteriors. It is reported separately and
    never replaces the visual-only hypothesis.
"""
from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass

import numpy as np

NEG_INF = -float("inf")


def _lse(*xs: float) -> float:
    m = max(xs)
    if m == NEG_INF:
        return NEG_INF
    return m + math.log(sum(math.exp(x - m) for x in xs))


@dataclass
class Hypothesis:
    text: str
    log_prob: float
    confidence: float  # posterior share among returned beams (0..1)


def greedy(log_probs: np.ndarray, charset: str, blank: int = 0) -> tuple[str, float]:
    """Best path. Returns (text, mean max-posterior over non-blank emissions)."""
    best = log_probs.argmax(-1)
    out, prev, conf = [], blank, []
    for t, k in enumerate(best):
        if k != blank and k != prev:
            out.append(charset[k - 1])
            conf.append(math.exp(log_probs[t, k]))
        prev = k
    return "".join(out), float(np.mean(conf)) if conf else 0.0


def beam_search(log_probs: np.ndarray, charset: str, beam: int = 16, top_k: int = 5, blank: int = 0,
                prune: float = -12.0) -> list[Hypothesis]:
    """CTC prefix beam search (Hannun et al. 2014), no language model."""
    T, C = log_probs.shape
    beams: dict[tuple, tuple[float, float]] = {(): (0.0, NEG_INF)}  # prefix -> (p_blank, p_nonblank)
    for t in range(T):
        lp = log_probs[t]
        # keep only symbols within `prune` nats of the frame's best (at most 8)
        order = np.argsort(-lp)[:8]
        cand = [int(c) for c in order if lp[c] > lp[order[0]] + prune] or [int(order[0])]
        nxt: dict[tuple, list[float]] = defaultdict(lambda: [NEG_INF, NEG_INF])
        for prefix, (pb, pnb) in beams.items():
            for c in cand:
                p = float(lp[c])
                if c == blank:
                    e = nxt[prefix]
                    e[0] = _lse(e[0], pb + p, pnb + p)
                    continue
                last = prefix[-1] if prefix else None
                np_ = prefix + (c,)
                e = nxt[np_]
                if c == last:
                    e[1] = _lse(e[1], pb + p)  # repeated char needs a blank in between
                    e2 = nxt[prefix]
                    e2[1] = _lse(e2[1], pnb + p)
                else:
                    e[1] = _lse(e[1], pb + p, pnb + p)
        beams = dict(sorted(((k, (v[0], v[1])) for k, v in nxt.items()), key=lambda kv: -_lse(*kv[1]))[:beam])
    scored = sorted(((k, _lse(*v)) for k, v in beams.items()), key=lambda kv: -kv[1])[:top_k]
    if not scored:
        return []
    z = _lse(*[s for _, s in scored])
    return [Hypothesis("".join(charset[c - 1] for c in k), float(s), float(math.exp(s - z))) for k, s in scored]


def ctc_log_likelihood(log_probs: np.ndarray, target: list[int], blank: int = 0) -> float:
    """log P(target | x) via the CTC forward algorithm (vectorised over states)."""
    T = log_probs.shape[0]
    ext = np.full(2 * len(target) + 1, blank, dtype=int)
    ext[1::2] = target
    S = len(ext)
    if len(target) > T:
        return NEG_INF
    # transitions from s-2 allowed only into non-blank states that differ from s-2
    skip = np.zeros(S, bool)
    skip[2:] = (ext[2:] != blank) & (ext[2:] != ext[:-2])
    emit = log_probs[:, ext]  # (T, S)
    alpha = np.full(S, NEG_INF)
    alpha[0] = emit[0, 0]
    if S > 1:
        alpha[1] = emit[0, 1]
    with np.errstate(invalid="ignore"):
        for t in range(1, T):
            a1 = np.concatenate([[NEG_INF], alpha[:-1]])
            a2 = np.where(skip, np.concatenate([[NEG_INF, NEG_INF], alpha[:-2]]), NEG_INF)
            alpha = np.logaddexp(np.logaddexp(alpha, a1), a2) + emit[t]
    return float(np.logaddexp(alpha[-1], alpha[-2])) if S > 1 else float(alpha[-1])


def lexicon_scores(log_probs: np.ndarray, charset: str, lexicon: list[str], top_k: int = 5) -> list[Hypothesis]:
    idx = {c: i + 1 for i, c in enumerate(charset)}
    words = [w for w in dict.fromkeys(lexicon) if w and all(c in idx for c in w)]
    if not words:
        return []
    try:  # batched exact CTC likelihoods via PyTorch's kernel (same quantity as ctc_log_likelihood)
        import torch
        T = log_probs.shape[0]
        lp = torch.from_numpy(np.ascontiguousarray(log_probs, np.float32))[:, None, :].expand(T, len(words), -1)
        tg = torch.tensor([idx[c] for w in words for c in w])
        ll = -torch.nn.functional.ctc_loss(lp, tg, torch.full((len(words),), T), torch.tensor([len(w) for w in words]),
                                           blank=0, reduction="none", zero_infinity=False)
        scored = [(w, float(v)) for w, v in zip(words, ll.tolist()) if math.isfinite(v)]
    except ImportError:
        scored = [(w, ctc_log_likelihood(log_probs, [idx[c] for c in w])) for w in words]
    scored = [s for s in scored if s[1] != NEG_INF]
    scored.sort(key=lambda kv: -kv[1])
    if not scored:
        return []
    z = _lse(*[s for _, s in scored])
    return [Hypothesis(w, float(s), float(math.exp(s - z))) for w, s in scored[:top_k]]


def edit_distance(a: str, b: str) -> int:
    d = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        prev, d[0] = d[0], i
        for j, cb in enumerate(b, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (ca != cb))
    return d[-1]


def cer(ref: str, hyp: str) -> float:
    return edit_distance(ref, hyp) / max(1, len(ref))


def wer(ref: str, hyp: str) -> float:
    r, h = ref.split(), hyp.split()
    # word-level edit distance
    d = list(range(len(h) + 1))
    for i, wr in enumerate(r, 1):
        prev, d[0] = d[0], i
        for j, wh in enumerate(h, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (wr != wh))
    return d[-1] / max(1, len(r))
