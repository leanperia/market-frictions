"""Convert target portfolio weights into environment actions."""

from __future__ import annotations

import numpy as np

EPS = 1e-8


def weights_to_logits(weights: np.ndarray) -> np.ndarray:
    """Return logits whose softmax is approximately ``weights``.

    ``weights`` has shape ``(1 + N,)``: cash first, then the N assets. The
    values must be non-negative and sum to 1. The portfolio environment applies
    a softmax to its action, so ``softmax(log(w + eps))`` reproduces ``w`` to
    within ``eps``.
    """
    return np.log(np.asarray(weights, dtype=np.float64) + EPS).astype(np.float32)
