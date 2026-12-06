import hashlib
from typing import Any

import numpy as np
import pytest

from recall_memory import bm25


def fake_embed(texts: list[str]) -> Any:
    """Deterministic bag-of-words embedder: each word hashes to a signed slot."""
    out = np.zeros((len(texts), 384), np.float32)
    for n, t in enumerate(texts):
        for w in bm25.words(t) or ["empty"]:
            h = hashlib.md5(w.encode()).digest()
            out[n, int.from_bytes(h[:4], "little") % 384] += 1 if h[4] & 1 else -1
        out[n] /= max(float(np.linalg.norm(out[n])), 1e-9)
    return out


@pytest.fixture
def embedder() -> Any:
    return fake_embed
