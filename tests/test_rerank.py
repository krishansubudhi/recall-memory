import os
from typing import Any

import numpy as np

from recall_memory import Memory, rerank


def pool_rows(n: int) -> list[dict[str, Any]]:
    roles = ["user", "assistant", "agent", "fact"]
    return [{"id": i + 1, "role": roles[i % 4], "score": .3 + .05 * i, "cos": .2 + .04 * i,
             "bm": 1.5 * i, "qw": 3, "ov": .33, "age": i,
             "line": "[2025-02-0%d 10:00 #%d] %s: a note about tulips" % (i + 1, i + 1,
                                                                     roles[i % 4])}
            for i in range(n)]


def test_features_shape() -> None:
    rng = np.random.default_rng(0)
    pool = pool_rows(5)
    v = rng.normal(size=(8, 384))
    x = rerank.features("when do tulips bloom", ["user: spring garden"], "2025-02-10T09:00",
                        pool, v[0], v[1], v[2], v[3:4], v[3:8])
    assert x.shape == (5, 35) and np.isfinite(x).all()
    assert x[0, 10] == 1.0 and x[1, 11] == 1.0 and x[2, 6] == 1.0 and x[3, 8] == 1.0


def test_fit_separates() -> None:
    rng = np.random.default_rng(1)
    X = rng.normal(size=(200, 35))
    y = (X[:, 0] + .5 * X[:, 3] > 0).astype(float)
    m = rerank.fit(X, y)
    acc = float(((m.score(X) > 0) == (y > 0)).mean())
    assert acc > .95


def test_save_load_round_trip(tmp_path: Any) -> None:
    rng = np.random.default_rng(2)
    m = rerank.fit(rng.normal(size=(50, 35)), rng.integers(0, 2, 50), threshold=.3)
    path = os.path.join(str(tmp_path), "w.npz")
    m.save(path)
    back = rerank.Linear.load(path)
    assert back is not None and back.threshold == .3
    x = rng.normal(size=(4, 35))
    assert np.allclose(back.score(x), m.score(x))
    assert rerank.Linear.load(os.path.join(str(tmp_path), "none.npz")) is None


def test_auto_recall_with_reranker(embedder: Any) -> None:
    mem = Memory(embed=embedder)
    a = mem.add("We planted tulip bulbs along the fence", ts="2025-01-05T10:00")
    mem.add("The car needs new tyres before winter", ts="2025-01-06T10:00")
    keep_all = rerank.Linear(np.zeros(36), np.zeros(35), np.ones(35), threshold=-1.0)
    got = mem.auto_recall("tulip bulbs fence", now="2025-01-07", reranker=keep_all)
    assert got.startswith("## Relevant past\n") and "#%d]" % a in got
    none = keep_all._replace(threshold=1.0)
    assert mem.auto_recall("tulip bulbs fence", now="2025-01-07", reranker=none) == ""
