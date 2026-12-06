"""An optional 35-feature linear reranker for `Memory.auto_recall`.

`features` turns one turn's recall pool into rows; `fit` trains a standardised
logistic regression on labelled rows; `Linear` scores them. No weights ship
with the library: train your own on your own labelled turns."""

import hashlib
import math
import os
import re
from collections.abc import Sequence
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt

Arr = npt.NDArray[np.float64]
NFEAT = 35
NOW = re.compile(r" \[now: [^\]]*\]")
HEAD = re.compile(r"^\[[^\]]*\]\s*([^:]*):\s*")
TS = re.compile(r"^\[(\d{4}-\d\d-\d\d \d\d:\d\d)")


def content(line: str) -> str:
    """A formatted memory line without its `[date #id] role:` head."""
    return HEAD.sub("", NOW.sub("", line), count=1).strip()


def texts(q: str, context: Sequence[str]) -> list[str]:
    """The texts to embed for one turn: query Q, context C, last line + query L,
    then each context line E."""
    qs = " ".join(q.split())
    return [qs, " \n".join(context) or "(none)", (list(context) or [""])[-1][-400:]
            + " \n" + qs, *context]


def key(s: str) -> str:
    """A cache key for a text, over the 260 characters that get embedded."""
    return hashlib.sha1(s[:260].encode(), usedforsecurity=False).hexdigest()


def hours(line: str, ts: str) -> float:
    m = TS.match(line)
    return max(0.0, float((np.datetime64(ts[:16]) - np.datetime64(m.group(1).replace(
        " ", "T"))) / np.timedelta64(1, "h"))) if m else 0.0


def features(q: str, context: Sequence[str], ts: str, pool: list[dict[str, Any]],
             Q: Arr, C: Arr, L: Arr, E: Arr, P: Arr) -> Arr:  # noqa: N803
    """(len(pool), 35) float64 rows for one turn. Each pool entry has
    score, cos, bm, qw, ov, age, role, id, line; P holds one vector per entry."""
    sc, co = np.array([p["score"] for p in pool]), np.array([p["cos"] for p in pool])
    lc, nc = P @ L, len(context)
    order = {id(p): r for r, p in enumerate(sorted(pool, key=lambda p: -p["score"]))}
    short, rows = float(len(" ".join(q.split()).split()) <= 4), []
    for j, p in enumerate(pool):
        v, role, body = P[j], p.get("role", ""), content(p["line"])
        agent, fact = float(role == "agent"), float(role == "fact")
        qc, cx = float(Q @ v), float(C @ v)
        em = float((E @ v).max()) if nc else 0.0
        el = float(E[-1] @ v) if nc else 0.0
        rows.append([
            p["cos"], p["score"], math.log1p(p["bm"]), p["ov"], math.log1p(p["qw"]),
            math.log1p(max(0, p["age"])), agent, 1.0 - fact,
            fact, float("(retired" in p["line"][:80]),
            float(role == "user"), float(role == "assistant"),
            math.log1p(len(body)), order[id(p)] / 30.0,
            p["score"] - sc.max(), p["cos"] - co.max(),
            (p["cos"] - co.mean()) / (co.std() + 1e-6),
            cx, float(Q @ C), qc, float(cx > 0.8),
            float(lc[j]), em, el, math.log1p(hours(p["line"], ts)),
            float(body.startswith("```html-card")), float(body.rstrip().endswith("?")),
            float("| before:" in body), float(lc[j] - lc.max()),
            p["cos"] * fact, p["cos"] * agent, float(lc[j]) * fact,
            qc * math.log1p(p["qw"]), p["score"] * fact, cx * short])
    return np.array(rows, np.float64).reshape(len(pool), NFEAT)


class Linear(NamedTuple):
    """w (d+1,) with the bias last; mu and sd (d,) standardise the features."""
    w: Arr
    mu: Arr
    sd: Arr
    threshold: float = 0.0

    @classmethod
    def load(cls, path: str) -> "Linear | None":
        if not os.path.exists(path):
            return None
        z = np.load(path)
        th = float(z["threshold"]) if "threshold" in z.files else 0.0
        return cls(z["w"], z["mu"], z["sd"], th)

    def save(self, path: str) -> None:
        with open(path, "wb") as f:
            np.savez(f, w=self.w, mu=self.mu, sd=self.sd,
                     threshold=np.array(self.threshold))

    def score(self, x: Arr) -> Arr:
        d = len(self.mu)
        out: Arr = ((x[:, :d] - self.mu) / self.sd) @ self.w[:d]
        return out + float(self.w[d])


def fit(X: Arr, y: Arr, l2: float = 1e-2, steps: int = 500,  # noqa: N803
        lr: float = 0.5, threshold: float = 0.0) -> Linear:
    """Logistic regression by full-batch gradient descent on standardised X."""
    X, y = np.asarray(X, np.float64), np.asarray(y, np.float64).ravel()
    mu, sd = X.mean(0), X.std(0)
    sd = np.where(sd > 1e-12, sd, 1.0)
    Z = np.hstack([(X - mu) / sd, np.ones((len(X), 1))])
    w = np.zeros(Z.shape[1])
    reg = np.r_[np.ones(Z.shape[1] - 1), 0.0]       # no penalty on the bias
    for _ in range(steps):
        p = 1 / (1 + np.exp(-np.clip(Z @ w, -30, 30)))
        w -= lr * (Z.T @ (p - y) / len(y) + l2 * reg * w)
    return Linear(w, mu, sd, threshold)
