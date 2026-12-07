"""Joint decoding of reversible pairs (variants B/D) and logit ensembling."""
import numpy as np

from .labels import BWD, EQV, FWD, NEG, INV


def log_softmax_np(x):
    x = x - x.max(1, keepdims=True)
    return x - np.log(np.exp(x).sum(1, keepdims=True))


def decode(logits, units, allow_neg_pair: bool = False):
    """Joint decoding of every reversible pair.

    For a pair (o, f) pick the label `a` of `o` that maximises
        log p_o(a) + log p_f(INV[a])
    and give `f` the label INV[a]. Single rows keep their argmax.

    allow_neg_pair=False : a pair may only be FORWARD/BACKWARD or EQUIVALENCE
                           (uses the dataset property that pairs are never NEGATIVE_OTHER)
    allow_neg_pair=True  : NEGATIVE_OTHER/NEGATIVE_OTHER is also a candidate (no such assumption)
    The result does not depend on which row of the pair is called `o` (INV is an involution).
    """
    lp = log_softmax_np(logits)
    pred = lp.argmax(1).copy()
    candidates = [BWD, EQV, FWD] + ([NEG] if allow_neg_pair else [])
    for o, f in units:
        if f is None:
            continue
        scores = [lp[o, a] + lp[f, INV[a]] for a in candidates]
        a = candidates[int(np.argmax(scores))]
        pred[o], pred[f] = a, INV[a]
    return pred


def average_logits(list_of_logits):
    """Mean of the log-probabilities of several models (same rows, same order)."""
    return np.mean([log_softmax_np(x) for x in list_of_logits], axis=0)
