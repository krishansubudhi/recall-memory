"""all-MiniLM-L6-v2 sentence embeddings in plain numpy, read from the
safetensors and vocab.txt in the Hugging Face cache. No torch, no hub client:
`embed()` returns None without the files (callers then use BM25 alone), and
nothing on that path ever downloads.

`fetch()` is the one exception, for install time only
(`python -m recall_memory.embed fetch`); it imports `urllib.request` lazily."""

import glob
import hashlib
import json
import os
import re
import struct
import sys
import unicodedata
from collections.abc import Callable
from typing import Any

import numpy as np

HF = "~/.cache/huggingface/hub/models--sentence-transformers--all-MiniLM-L6-v2"
ENV = "RECALL_MEMORY_EMBED_DIR"
MAX_TOKENS, HEADS = 256, 12
PUNCT = re.compile(r"[^\W_]+|[^\w\s]|_")
_MODEL: dict[str, Any] = {}

OFF_HINT = "semantic memory off: run python -m recall_memory.embed fetch"

# Optional telemetry hook: called with the token count of every embed() batch
# (after tokenisation, before the forward pass). Set it to meter usage.
on_embed: Callable[[int], None] | None = None

# A pinned commit (not `main`, which moves) and the sha256 of each file read.
REPO = "sentence-transformers/all-MiniLM-L6-v2"
REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
FILES = {
    "model.safetensors":
        "53aa51172d142c89d9012cce15ae4d6cc0ca6895895114379cacb4fab128d9db",
    "vocab.txt":
        "07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3",
}


def _dir() -> str:
    got = os.environ.get(ENV) or next(iter(sorted(glob.glob(
        os.path.expanduser(HF + "/snapshots/*/model.safetensors")))), "")
    return got if os.path.isdir(got) else os.path.dirname(got)


def _load() -> dict[str, Any]:
    if not _MODEL:
        d = _dir()
        with open(os.path.join(d, "model.safetensors"), "rb") as f:
            head = json.loads(f.read(struct.unpack("<Q", f.read(8))[0]))
            raw = f.read()
        _MODEL["w"] = {k: np.frombuffer(raw[v["data_offsets"][0]:v["data_offsets"][1]],
                                        np.float32).reshape(v["shape"])
                       for k, v in head.items() if v.get("dtype") == "F32"}
        with open(os.path.join(d, "vocab.txt"), encoding="utf-8") as f:
            _MODEL["vocab"] = {t.rstrip("\n"): i for i, t in enumerate(f)}
    return _MODEL


def available() -> bool:
    """True if `embed()` would work. Cheap after the first call (cached)."""
    try:
        _load()
    except (OSError, StopIteration, KeyError, ValueError):
        return False
    return True


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(cache_root: str = "") -> str:
    """Install time only: download whichever of `FILES` is missing or wrong
    into the snapshot directory `_dir()` looks in. A no-op when present.
    Plain `urllib`, a pinned revision, a sha256 check on every file."""
    import urllib.request
    out = os.path.join(cache_root or os.path.expanduser(HF), "snapshots", REVISION)
    os.makedirs(out, exist_ok=True)
    for name, want in FILES.items():
        dest = os.path.join(out, name)
        if os.path.exists(dest) and _sha256(dest) == want:
            continue
        url = "https://huggingface.co/%s/resolve/%s/%s" % (REPO, REVISION, name)
        tmp = dest + ".part"
        with urllib.request.urlopen(url, timeout=60) as resp, open(tmp, "wb") as f:
            while chunk := resp.read(1 << 20):
                f.write(chunk)
        got = _sha256(tmp)
        if got != want:
            os.remove(tmp)
            raise ValueError("%s: sha256 %s, expected %s" % (name, got, want))
        os.replace(tmp, dest)
    return out


def tokens(text: str, vocab: dict[str, int]) -> list[int]:
    """[CLS] wordpieces [SEP]: lowercased, accents stripped, punctuation split."""
    text = "".join(c for c in unicodedata.normalize("NFD", text.lower())
                   if unicodedata.category(c) != "Mn")
    out = [vocab["[CLS]"]]
    for word in PUNCT.findall(text):
        start, pieces = 0, []
        while start < len(word):
            end = len(word)
            while end > start and ("##" * (start > 0) + word[start:end]) not in vocab:
                end -= 1
            if end == start:
                pieces = [vocab["[UNK]"]]
                break
            pieces.append(vocab["##" * (start > 0) + word[start:end]])
            start = end
        out += pieces
    return out[:MAX_TOKENS - 1] + [vocab["[SEP]"]]


def _norm(x: Any, w: dict[str, Any], p: str) -> Any:
    mu, var = x.mean(-1, keepdims=True), x.var(-1, keepdims=True)
    return (x - mu) / np.sqrt(var + 1e-12) * w[p + ".weight"] + w[p + ".bias"]


def _gelu(x: Any) -> Any:
    """Exact (erf) GELU via Abramowitz-Stegun 7.1.26, |error| < 1.5e-7."""
    z = np.abs(x) / np.sqrt(2)
    t = 1 / (1 + .3275911 * z)
    poly = t * (.254829592 + t * (-.284496736 + t * (1.421413741 + t * (
        -1.453152027 + t * 1.061405429))))
    return .5 * x * (1 + np.sign(x) * (1 - poly * np.exp(-z * z)))


def embed(texts: list[str]) -> Any:
    """(n, 384) unit vectors, mean-pooled like sentence-transformers; None if
    the model is not on disk."""
    if len(texts) > 32:
        parts = [embed(texts[i:i + 32]) for i in range(0, len(texts), 32)]
        return None if any(p is None for p in parts) else np.concatenate(parts)
    try:
        m = _load()
    except (OSError, StopIteration, KeyError, ValueError):
        return None
    w, ids = m["w"], [tokens(t, m["vocab"]) for t in texts]
    if on_embed is not None:
        on_embed(sum(map(len, ids)))
    n, ln = len(ids), max(map(len, ids), default=1)
    tok, mask = np.zeros((n, ln), np.int64), np.zeros((n, ln), np.float32)
    for i, row in enumerate(ids):
        tok[i, :len(row)], mask[i, :len(row)] = row, 1
    e = "embeddings."
    x = (w[e + "word_embeddings.weight"][tok] + w[e + "token_type_embeddings.weight"][0]
         + w[e + "position_embeddings.weight"][:ln])
    x = _norm(x, w, e + "LayerNorm")
    bias = (1 - mask)[:, None, None, :] * -1e9
    for k in range(6):
        p = "encoder.layer.%d." % k

        def lin(v: Any, name: str, p: str = p) -> Any:
            return v @ w[p + name + ".weight"].T + w[p + name + ".bias"]
        q, kk, v = (lin(x, "attention.self." + s).reshape(n, ln, HEADS, -1)
                    .transpose(0, 2, 1, 3) for s in ("query", "key", "value"))
        a = q @ kk.transpose(0, 1, 3, 2) / np.sqrt(q.shape[-1]) + bias
        a = np.exp(a - a.max(-1, keepdims=True))
        ctx = (a / a.sum(-1, keepdims=True)) @ v
        ctx = ctx.transpose(0, 2, 1, 3).reshape(n, ln, -1)
        x = _norm(x + lin(ctx, "attention.output.dense"), w,
                  p + "attention.output.LayerNorm")
        x = _norm(x + lin(_gelu(lin(x, "intermediate.dense")), "output.dense"), w,
                  p + "output.LayerNorm")
    pooled = (x * mask[..., None]).sum(1) / mask.sum(1, keepdims=True)
    return (pooled / np.linalg.norm(pooled, axis=1, keepdims=True)).astype(np.float32)


def main(argv: list[str]) -> int:
    """`fetch [cache_root]` downloads the model; `check` reports availability."""
    if argv[:1] == ["fetch"]:
        print(fetch(argv[1] if len(argv) > 1 else ""))
        return 0
    if argv[:1] == ["check"]:
        print("available" if available() else OFF_HINT)
        return 0 if available() else 1
    print("usage: python -m recall_memory.embed fetch [cache_root] | check", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
