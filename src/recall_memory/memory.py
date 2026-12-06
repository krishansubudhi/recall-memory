"""The memory store: SQLite items, a BM25 + MiniLM hybrid index, search and
auto-recall.

Rows: a user line (any role but assistant/agent) is one row, carried with the
assistant line just before it as context. An assistant or agent message with
at least 80 spoken characters is cut into 600-character passages every 500
characters (first 4000 only). A "fact" never ages in auto-recall."""

import datetime
import json
import math
import re
import sqlite3
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, Union

import numpy as np
import numpy.typing as npt

from . import bm25, rerank
from . import embed as _embed

Embedder = Callable[[list[str]], Any]
EmbedArg = Union[Embedder, None, Literal["default"]]

MARKUP = re.compile(r"<style\b.*?</style>|<[^>]+>", re.S | re.I)
# Context characters kept with a user line; spoken characters an assistant
# message needs; passage length, step and cap; user-row boost over passages;
# passage cosine weight in fusion.
CTX, SPOKEN, PASS, STEP, CAP, BOOST, COSW = 300, 80, 600, 500, 4000, 1.1, .15
# RRF k, BM25 floor for a row with no vector, length under which a row is
# embedded together with its context.
RRF_K, BM_MIN, SHORT = 60, 4.0, 30
SPEAKERS = ("assistant", "agent")

SCHEMA = """
CREATE TABLE IF NOT EXISTS items(id INTEGER PRIMARY KEY, ts TEXT, role TEXT,
    text TEXT, ctx TEXT NULL, meta TEXT);
CREATE TABLE IF NOT EXISTS vecs(key INTEGER PRIMARY KEY, vec BLOB);
"""


@dataclass
class Hit:
    id: int
    ts: str
    role: str
    text: str
    meta: dict[str, Any] = field(default_factory=dict)
    score: float = 0.0


def vkey(r: dict[str, Any]) -> int:
    """A vector per passage, else per item."""
    return int(r.get("key", r["id"]))


class Index(bm25.Index):
    """BM25 over rows, oldest first, with a small recency nudge so of two equal
    matches the newer ranks first. `vecs`: one row per row, zeros where a row
    has none, or None when no row has one."""

    def __init__(self, rows: list[dict[str, Any]], vecs: Any = None) -> None:
        self.rows, self.vecs, ts = rows, vecs, [r["ts"] for r in rows]
        self.day = np.array([t[:10] * t[:1].isdigit() or "1970" for t in ts], "M8[D]")
        self.chat = np.array([r["role"] != "fact" for r in rows], bool)
        super().__init__([r["text"] + " " + r.get("ctx", "") for r in rows])

    def score(self, query: str, ctx: str = "") -> list[tuple[float, int]]:  # type: ignore[override]
        """`ctx`'s match counts for .3 of `query`'s own."""
        got: dict[int, float] = {}
        for w, q in ((1.0, query), (.3, ctx)):
            for s, i in super().score(q) if q else ():
                got[i] = got.get(i, 0.0) + w * s
        n = len(self.rows)
        return sorted(((s * (1 + .25 * i / max(1, n)), i) for i, s in got.items()),
                      reverse=True)


def clip(text: str, cap: int) -> str:
    text = str(text or "").strip()
    return text if len(text) <= cap else text[:cap] + "…"


def line(r: dict[str, Any], cap: int = 200) -> str:
    """One row in about `cap` characters:
    `[2026-03-14 09:30 #12] user: Book the cabin | before: Which weekend?`."""
    head = "[%s #%d] %s: " % (r["ts"][:16].replace("T", " "), r["id"], r["role"])
    ctx = str(r.get("ctx", ""))
    said = "" if ctx.startswith("```") else " ".join(ctx.split())
    room = max(20, cap - len(head) - 13)       # the " | before: " and two ellipses
    mine = min(600 if r.get("passage") else 150, room * 2 // 3 if said else room)
    ctx = " | before: " + clip(said, min(80, room - mine)) if said else ""
    return head + clip(" ".join(str(r["text"]).split()), mine) + ctx


def _today() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d")


class Memory:
    """A memory in one SQLite file (":memory:" for a throwaway one)."""

    def __init__(self, path: str = ":memory:", embed: EmbedArg = "default") -> None:
        self.path = path
        self.embed: Embedder | None = _embed.embed if embed == "default" else (
            embed if callable(embed) else None)
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.executescript(SCHEMA)
        self.db.commit()
        self._version = 0
        self._ix: tuple[int, Index] | None = None

    # --- store ---------------------------------------------------------------

    def _insert(self, text: str, meta: dict[str, Any] | None, role: str, ts: str,
                ctx: str | None) -> int:
        ts = ts or datetime.datetime.now(datetime.timezone.utc).strftime(
            "%Y-%m-%dT%H:%M:%SZ")   # no stamp: now, so auto-recall does not age it
        cur = self.db.execute(
            "INSERT INTO items(ts, role, text, ctx, meta) VALUES (?,?,?,?,?)",
            (ts, role, text, ctx, json.dumps(meta or {})))
        return int(cur.lastrowid or 0)

    def add(self, text: str, meta: dict[str, Any] | None = None, *, role: str = "user",
            ts: str = "", ctx: str | None = None) -> int:
        """Store one item; returns its id."""
        with self.db:
            got = self._insert(text, meta, role, ts, ctx)
        self._version += 1
        return got

    def add_many(self, items: Iterable[dict[str, Any]]) -> list[int]:
        """Store many items (dicts with text and optional meta, role, ts, ctx) in
        one transaction; returns their ids."""
        with self.db:
            out = [self._insert(d["text"], d.get("meta"), d.get("role", "user"),
                                d.get("ts", ""), d.get("ctx")) for d in items]
        self._version += 1
        return out

    def get(self, id: int) -> Hit | None:  # noqa: A002
        r = self.db.execute("SELECT id, ts, role, text, meta FROM items WHERE id=?",
                            (id,)).fetchone()
        return Hit(r[0], r[1], r[2], r[3], json.loads(r[4] or "{}")) if r else None

    def delete(self, id: int) -> None:  # noqa: A002
        with self.db:
            self.db.execute("DELETE FROM items WHERE id=?", (id,))
            self.db.executemany("DELETE FROM vecs WHERE key=?",
                                [(id + j * 10 ** 7,) for j in range(CAP // STEP)])
        self._version += 1

    def __len__(self) -> int:
        return int(self.db.execute("SELECT COUNT(*) FROM items").fetchone()[0])

    def close(self) -> None:
        self.db.close()

    def __enter__(self) -> "Memory":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # --- index ---------------------------------------------------------------

    def _scan(self) -> list[dict[str, Any]]:
        """Every item as rows, in id order."""
        rows: list[dict[str, Any]] = []
        said = ""
        for id_, ts, role, raw, ctx in self.db.execute(
                "SELECT id, ts, role, text, ctx FROM items ORDER BY id"):
            text = str(raw or "").strip()
            if role == "assistant":
                said = text
            if role in SPEAKERS:
                plain = " ".join(MARKUP.sub(" ", text).split())
                if len(plain) < SPOKEN:
                    continue
                for k in range(0, max(1, min(len(plain), CAP) - PASS + STEP), STEP):
                    rows.append({"id": id_, "ts": ts or "", "text": plain[k:k + PASS],
                                 "ctx": "", "key": id_ + k // STEP * 10 ** 7,
                                 "role": role, "passage": True})
            elif text:
                c = "" if role == "fact" else ctx if ctx is not None else said[:CTX]
                rows.append({"id": id_, "ts": ts or "", "text": text[:1000], "ctx": c,
                             "role": role})
        return rows

    def index(self) -> Index:
        """The index over every item, rebuilt only when items changed."""
        if self._ix is None or self._ix[0] != self._version:
            rows = sorted(self._scan(), key=lambda r: r["ts"])
            self._ix = (self._version, Index(rows, self._vectors(rows)))
        return self._ix[1]

    def _have(self) -> dict[int, bytes]:
        return {int(k): bytes(v) for k, v in self.db.execute("SELECT key, vec FROM vecs")}

    def _vectors(self, rows: list[dict[str, Any]]) -> Any:
        """(n, 384) unit vectors, zeros for a row with none, or None if there
        are none at all. Missing ones are embedded first, short texts first."""
        have = self._have()
        miss = sorted((r for r in rows if vkey(r) not in have),
                      key=lambda r: len(r["text"]))
        if miss and self._fill(miss):
            have = self._have()
        if not have or not rows:
            return None
        zero = np.zeros(len(np.frombuffer(next(iter(have.values())), np.float16)),
                        np.float32)
        return np.stack([np.frombuffer(b, np.float16).astype(np.float32)
                         if (b := have.get(vkey(r))) else zero for r in rows])

    def _fill(self, miss: list[dict[str, Any]]) -> bool:
        if self.embed is None:
            return False
        for i in range(0, len(miss), 32):
            got = self.embed([r["text"][:PASS] + (" " + r["ctx"][:150] if len(
                r["text"]) < SHORT else "") for r in miss[i:i + 32]])
            if got is None:
                return False
            with self.db:
                self.db.executemany("INSERT OR REPLACE INTO vecs(key, vec) VALUES (?,?)", [
                    (vkey(r), v.tobytes()) for r, v in zip(
                        miss[i:i + 32], np.asarray(got).astype(np.float16), strict=True)])
        return True

    def _query_vec(self, ix: Index, q: str) -> Any:
        if ix.vecs is None or self.embed is None:
            return None
        return self.embed([q[:260]])

    # --- search --------------------------------------------------------------

    def ranked(self, query: str, ctx: str = "") -> list[tuple[int, float]]:
        """(row position, fused score) best first, one per item: BM25 rank and
        cosine rank fused by reciprocal rank fusion (BM25 alone with no
        vectors). Passages weigh .15 in the cosine list; user rows get a 1.1
        boost in the final order."""
        ix = self.index()
        bm = {i: s for s, i in ix.score(query, ctx)}
        q = self._query_vec(ix, query)
        cos = None if q is None else ix.vecs @ q[0]
        fused = {i: 1 / (RRF_K + r) for r, i in enumerate(list(bm)[:60])}
        if cos is not None:
            for r, i in enumerate(np.argsort(-cos)[:60]):
                if cos[i] > 0:
                    fused[int(i)] = fused.get(int(i), 0) + (
                        COSW if ix.rows[i].get("passage") else 1) / (RRF_K + r)
        best: dict[int, int] = {}
        for i in sorted(fused, key=lambda i: -fused[i] * (
                BOOST if not ix.rows[i].get("passage") else 1)):
            best.setdefault(ix.rows[i]["id"], i)
        return [(i, fused[i]) for i in best.values()]

    def search(self, query: str, k: int = 10, *, ctx: str = "") -> list[Hit]:
        """The best `k` items for `query`; `ctx` (say, the previous turn) counts
        for .3 of the query in BM25."""
        ix, out = self.index(), []
        for i, s in self.ranked(query, ctx)[:k]:
            h = self.get(ix.rows[i]["id"])
            if h is not None:
                h.score = s
                out.append(h)
        return out

    # --- auto-recall ---------------------------------------------------------

    def _scored(self, q: str, now: str, per_day: float, w: float
                ) -> tuple[list[tuple[float, int]], "npt.NDArray[Any]", dict[int, float]]:
        """Rows with a BM25 hit, best first: cosine (less `per_day` a day of age,
        facts excepted) or, with no vector, 1 when BM25 >= 4; plus `w` log1p BM25."""
        ix, day = self.index(), np.datetime64((now or _today())[:10])
        v = self._query_vec(ix, q)
        raw = ix.vecs @ v[0] if v is not None else np.zeros(len(ix.rows))
        cos = raw - per_day * (day - ix.day).astype(int) * ix.chat
        bm = {i: b for b, i in ix.score(q)}
        return sorted(((float(cos[i]) if v is not None and ix.vecs[i].any() else float(
            b >= BM_MIN)) + w * math.log1p(b), i) for i, b in bm.items())[::-1], raw, bm

    def auto_recall(self, message: str, *, k: int = 5, now: str = "",
                    exclude: Iterable[int] = (), max_chars: int = 6000,
                    floor: float = .70, fact_floor: float = .56, per_day: float = .04,
                    bm25_weight: float = .12, reranker: "rerank.Linear | None" = None,
                    context: Sequence[str] = ()) -> str:
        """A `## Relevant past` block for `message`: rows over the floor, one per
        item, oldest first, within `max_chars`; "" when nothing clears it."""
        q = " ".join(str(message).split())
        if not q or not len(self):
            return ""
        ix, skip = self.index(), set(exclude)
        if reranker is not None:
            return self._reranked(q, message, ix, now or _today(), per_day, bm25_weight,
                                  reranker, context, k, max_chars, skip)
        best: dict[str, int] = {q: -1}      # -1: the message itself
        ids: dict[int, int] = {}
        for sc, i in self._scored(q, now, per_day, bm25_weight)[0]:
            r = ix.rows[i]
            if sc >= (fact_floor if r["role"] == "fact" else floor) and r["id"] not in (
                    ids) and r["id"] not in skip:
                best.setdefault(" ".join(r["text"].split()), ids.setdefault(r["id"], i))
            if len(best) > 3 * k or sc < min(floor, fact_floor):
                break
        got = [i for i in best.values() if i >= 0][:k]
        return _block([line(ix.rows[i], 300) for i in sorted(got)], max_chars)

    def _reranked(self, q: str, message: str, ix: Index, now: str, per_day: float,
                  w: float, model: "rerank.Linear", context: Sequence[str], k: int,
                  room: int, skip: set[int]) -> str:
        """auto_recall by `model` over the pool: best 30 scoring >= .25, one per text."""
        if self.embed is None or ix.vecs is None:
            return ""
        scored, raw, bm = self._scored(q, now, per_day, w)
        pool: list[dict[str, Any]] = []
        seen, qw, day = {q}, set(bm25.words(q)), np.datetime64(now[:10])
        for sc, i in scored:
            r, key = ix.rows[i], " ".join(ix.rows[i]["text"].split())
            if sc < .25 or len(pool) >= 30:
                break
            if key in seen or r["id"] in skip:
                continue
            seen.add(key)
            pool.append({
                "pos": i, "id": r["id"], "role": r["role"], "score": round(sc, 4),
                "cos": round(float(raw[i]), 4), "bm": round(bm.get(i, 0), 3),
                "qw": len(qw), "ov": round(len(qw & set(ix.toks[i])) / max(1, len(qw)), 3),
                "age": int((day - ix.day[i]).astype(int)), "line": line(r, 300)})
        if not pool:
            return ""
        tv = self.embed(rerank.texts(message, context))
        pv = self.embed([rerank.content(p["line"])[:260] for p in pool])
        if tv is None or pv is None:
            return ""
        tv, pv = np.asarray(tv, np.float64), np.asarray(pv, np.float64)
        x = rerank.features(message, context, now, pool, tv[0], tv[1], tv[2],
                            tv[3:3 + len(context)], pv)
        rs, got, ids = model.score(x), list[dict[str, Any]](), set[int]()
        for j in sorted(range(len(pool)), key=lambda j: -rs[j]):
            p = pool[j]
            if rs[j] >= model.threshold and p["id"] not in ids and len(got) < k:
                ids.add(p["id"])
                got.append(p)
        return _block([p["line"] for p in sorted(got, key=lambda p: p["pos"])], room)


def _block(lines: list[str], room: int) -> str:
    out = ["## Relevant past"]
    for s in lines:
        if len("\n".join(out + [s])) <= room:
            out.append(s)
    return "\n".join(out) if out[1:] else ""
