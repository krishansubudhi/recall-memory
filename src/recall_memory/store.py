"""Store: a SQLite store of derived memory rows (facts, lessons, traps...) per role.

add (near-twin dedupe), update (audit-logged), drop, recall (centred cosine + BM25,
RRF-fused, read-only), list, block (a prompt-ready memory section) and ingest
(LLM extraction with verbatim-quote receipts). stdlib + numpy; the embedder and
the LLM are plain callables the caller supplies."""
import json
import re
import sqlite3
import threading
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field, replace
from datetime import UTC, datetime
from typing import Any

import numpy as np

from .bm25 import Index, codes, jaccard, rrf, words

Embed = Callable[[list[str]], "np.ndarray | None"]
Llm = Callable[[str], str]
SCHEMA = """PRAGMA journal_mode=WAL; PRAGMA busy_timeout=10000;
CREATE TABLE IF NOT EXISTS rows (id TEXT PRIMARY KEY, ts TEXT NOT NULL,
  role TEXT NOT NULL, kind TEXT NOT NULL, text TEXT NOT NULL,
  pinned INTEGER NOT NULL DEFAULT 0, meta TEXT NOT NULL DEFAULT '{}',
  gone TEXT NOT NULL DEFAULT '', vec BLOB);
CREATE INDEX IF NOT EXISTS rows_live ON rows(role, kind) WHERE gone = '';
CREATE TABLE IF NOT EXISTS log (n INTEGER PRIMARY KEY, ts TEXT, id TEXT, by TEXT,
  why TEXT, before TEXT);
"""
TOP, BM_MIN, SAME, ADMIN = 60, 4.0, .7, "*"   # ADMIN: update any role's row
FLOOR, REL, GATE = .2, .7, .33   # floors; a hit keeps REL of the best; GATE: abstain
MARGIN = .04   # ...unless the best clears the runner-up by this: an answer stands out
PIN_SHARE = .6   # of block()'s room, the most pinned=2 rows may take
DIM = 384   # vector width used to tell f16 (2*DIM bytes) from f32 blobs
POOL = ThreadPoolExecutor(4, "recall-memory-rerank")   # a hung llm call is abandoned


def now() -> str:
    """UTC ISO stamp to the second."""
    return datetime.now(UTC).isoformat(timespec="seconds")


def day(ts: str) -> float:
    """Epoch days of an ISO stamp (naive is UTC), nan when unparseable."""
    try:
        return datetime.fromisoformat(ts).replace(tzinfo=UTC).timestamp() / 86400
    except ValueError:
        return float("nan")


@dataclass
class Row:
    """One memory row; score is set by recall only."""

    id: str
    ts: str
    role: str
    kind: str
    text: str
    pinned: int = 0
    meta: dict[str, Any] = field(default_factory=dict)
    gone: str = ""
    score: float = 0.0


Rows = list[Row]
Vec = np.ndarray | None


def decode(blob: bytes | None, dim: int = DIM) -> Vec:
    """A stored vector as float32: f16 when the blob is 2*dim bytes, else f32."""
    if blob is None:
        return None
    return np.frombuffer(blob, np.float16 if len(blob) == 2 * dim else np.float32
                         ).astype(np.float32)


def line(r: Row) -> str:
    """`- r12 2026-11-05 #27098: text`: id, day, first `meta["src"]` id, a trap marked."""
    src = "".join(" #%s" % s for s in r.meta.get("src", [])[:1])
    return "- %s %s%s: %s%s" % (r.id, r.ts[:10], src, "Trap: " * (r.kind == "trap"),
                                r.text)


def _row(r: sqlite3.Row) -> Row:
    return Row(r["id"], r["ts"], r["role"], r["kind"], r["text"], r["pinned"],
               json.loads(r["meta"]), r["gone"])


class Store:
    """The built-in SQLite memory."""

    def __init__(self, path: str, embed: Embed | None = None, *, f16: bool = False,
                 dim: int = DIM) -> None:
        """Open (creating if needed) the db at `path`; `f16` stores new vectors as
        float16; `dim` is the embedder's width, used to read f16 blobs back."""
        self.db = sqlite3.connect(path, timeout=10, isolation_level=None,
                                  check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA)
        self.embed, self.lock = embed, threading.RLock()   # writes + view growth
        self.f16, self.dim = f16, dim
        self.cache: dict[tuple[Any, ...], _View] = {}

    def _embed(self, text: str) -> Vec:
        if not self.embed:
            return None
        try:
            v = np.asarray(self.embed([text]), np.float32)[0]
        except Exception:  # noqa: BLE001 -- a failed or None embed: the row is BM25-only
            return None
        n = float(np.linalg.norm(v))
        return v / n if n else None

    def _blob(self, v: Vec) -> bytes | None:
        return None if v is None else v.astype(
            np.float16 if self.f16 else np.float32).tobytes()

    def _log(self, row: Row, by: str, why: str) -> None:
        self.db.execute("INSERT INTO log(ts, id, by, why, before) VALUES (?,?,?,?,?)",
                        (now(), row.id, by, why, json.dumps(asdict(row))))

    def _twin(self, role: str, kinds: tuple[str, ...], text: str, vec: Vec,
              dedupe: float, skip: str) -> Row | None:
        v, ws = self._view((role,), kinds), set(words(text))
        sims = (v.mat[:len(v.rows)] @ vec if vec is not None and len(vec) == v.dim
                else None)
        for i in np.argsort(-sims) if sims is not None else range(len(v.rows)):
            r = v.rows[i]
            if r.id != skip and (sims[i] >= dedupe if sims is not None and v.has[i]
                                 else jaccard(ws, set(v.idx.toks[i])) >= SAME):
                return replace(r)
            if sims is not None and sims[i] < dedupe and all(v.has):
                break
        return None

    def add(self, role: str, text: str, kind: str = "fact", *, pinned: int = 0,
            meta: dict[str, Any] | None = None, ts: str = "", id: str = "",  # noqa: A002
            dedupe: float = .85, also: Sequence[str] = ()) -> str:
        """Write a row, folding in a near-twin (a pinned or `also` one only counts)."""
        meta, ts, vec = dict(meta or {}), ts or now(), self._embed(text)
        with self.lock:
            twin = dedupe > 0 and self._twin(role, (kind, *also), text, vec, dedupe, id)
            if twin:
                meta["seen"] = int(twin.meta.get("seen", 1)) + int(meta.get("seen", 1))
                if twin.pinned or twin.kind != kind:
                    self.update(twin.id, role, by="dedupe", meta={"seen": meta["seen"]})
                    return twin.id
                self.update(twin.id, role, by="dedupe", gone=now())
            self.db.execute("BEGIN IMMEDIATE")   # two writers never pick one id
            try:
                id = id or "r%d" % (1 + (self.db.execute(  # noqa: A001
                    "SELECT MAX(CAST(substr(id, 2) AS INT)) FROM rows"
                    " WHERE id GLOB 'r[0-9]*'").fetchone()[0] or 0))
                self.db.execute("INSERT OR IGNORE INTO rows VALUES(?,?,?,?,?,?,?,'',?)",
                                (id, ts, role, kind, text, pinned, json.dumps(meta),
                                 self._blob(vec)))
            finally:
                self.db.execute("COMMIT")
        return id

    def get(self, id: str) -> Row | None:  # noqa: A002
        """The row with this id, live or gone."""
        r = self.db.execute("SELECT * FROM rows WHERE id=?", (id,)).fetchone()
        return _row(r) if r else None

    def update(self, id: str, role: str, *, by: str, why: str = "",  # noqa: A002
               approved: bool = False, **fields: Any) -> bool:
        """Change fields/merge meta as `role` (ADMIN: any); a pin needs `approved`."""
        with self.lock:
            row = self.get(id)
            sets = {k: v for k, v in fields.items()
                    if k in ("pinned", "kind", "gone", "text", "ts")}
            if row is None or role not in (ADMIN, row.role) or (
                    row.pinned and sets and not approved):
                return False
            if "meta" in fields:
                sets["meta"] = json.dumps({**row.meta, **fields["meta"]})
            if "text" in fields:
                v = self._embed(fields["text"])
                sets["vec"] = self._blob(v)
            self._log(row, by, why)
            if sets:
                self.db.execute("UPDATE rows SET %s WHERE id=?" % ", ".join(  # noqa: S608
                    "%s=?" % k for k in sets), (*sets.values(), id))
            return True

    def drop(self, id: str) -> None:  # noqa: A002
        """Gone for good: the row and its log entries (a hard delete keeps no copy)."""
        with self.lock:
            self.db.execute("DELETE FROM rows WHERE id=?", (id,))
            self.db.execute("DELETE FROM log WHERE id=?", (id,))
            self.cache.clear()

    def log(self, since: str = "") -> list[dict[str, Any]]:
        """The audit trail, oldest first."""
        return [dict(r) | {"before": json.loads(r["before"])} for r in self.db.execute(
            "SELECT * FROM log WHERE ts >= ? ORDER BY n", (since,))]

    def _view(self, roles: tuple[str, ...], kinds: tuple[str, ...]) -> "_View":
        """These roles'/kinds' live rows; an append-only write extends the cache."""
        with self.lock:
            stamp = (self.db.execute("PRAGMA data_version").fetchone()[0],
                     self.db.total_changes)
            logn = self.db.execute("SELECT MAX(n) FROM log").fetchone()[0]
            v = self.cache.get((roles, kinds))
            if v is None or v.logn != logn:
                v = self.cache[(roles, kinds)] = _View(logn, self.dim)
            if v.stamp != stamp:
                v.extend(self.db.execute(
                    "SELECT rowid, * FROM rows WHERE gone='' AND rowid>?"  # noqa: S608
                    " AND role IN (%s)%s"
                    " ORDER BY rowid" % (",".join("?" * len(roles)), (kinds and (
                        " AND kind IN (%s)" % ",".join("?" * len(kinds)))) or ""),
                    (v.top, *roles, *kinds)).fetchall())
                v.stamp = stamp
            return v

    def recall(self, roles: str | Sequence[str], query: str, *,
               kinds: Sequence[str] = (), k: int = 5, floor: float = FLOOR,
               pins: bool = False, rerank: Llm | None = None,
               rerank_s: float = 20.0, gate: float = GATE,
               margin: float = MARGIN) -> Rows:
        """Vector (centred cosine) and BM25 ranks fused (RRF), cut below `floor` or far
        under the best; pins first; an absent code, or a best cosine under `gate` that
        stands under `margin` clear of the runner-up (no strong BM25 word; calibrated
        on 19 memory cases: unknowns gap <.03, zero-overlap answers >.05) finds
        nothing. READ-ONLY."""
        roles = (roles,) if isinstance(roles, str) else tuple(roles)
        v = self._view(roles, tuple(kinds))
        rows, n = v.rows, len(v.rows)
        head = [i for t in (2, 1) for i in sorted(
            (i for i, r in enumerate(rows) if pins and r.pinned == t),
            key=lambda i: rows[i].ts, reverse=True)[:10]]
        want = codes(query)   # CAR-7741-209 is 3 words; a long brief keeps its words
        if want and len(words(query)) <= 3 * len(want) + 2 and not any(
                c in r.text.lower() for c in want for r in rows):
            return [replace(rows[i]) for i in head]
        bm = {i: s for s, i in v.idx.score(query)[:TOP]}
        qv = self._embed(query) if v.dim else None
        cos = (centred(v.mat[:n], qv, v.has[:n]) if qv is not None
               and len(qv) == v.dim else np.zeros(n))
        best, bmax = float(cos.max(initial=0)), max(bm.values(), default=0)
        gap = best - float(np.partition(cos, -2)[-2]) if n > 1 else best
        floor = 9.0 if (qv is not None and best < gate and gap < margin
                        and bmax < BM_MIN) else floor
        vtop = [int(i) for i in np.argsort(-cos)[:TOP] if cos[i] >= max(
            floor, best * REL)]
        btop = [i for i in bm if bm[i] >= max(bmax * REL, BM_MIN * (lex := (
            qv is None or not v.has[i]))) and (lex or cos[i] >= floor)]
        today = datetime.now(UTC).timestamp() / 86400
        hits: list[tuple[float, int]] = []
        for i, s in rrf(btop, vtop).items():
            age = today - v.days[i]
            fresh = i not in head and not rows[i].pinned and not np.isnan(age)
            hits.append((s * (1 + .1 * 2 ** (-age / 30) if fresh else 1), i))
        out = [replace(rows[i], score=s) for s, i in sorted(hits, reverse=True)
               if i not in head]
        if rerank:
            out = llm_rerank(query, out, rerank, rerank_s)
        return [replace(rows[i]) for i in head] + out[:k]

    def list(self, role: str = "", kind: str = "", *, gone: bool = False) -> Rows:
        """Rows by role/kind, oldest first; tombstoned ones only when gone. Takes no
        lock, so it is safe to call while holding a caller's own lock."""
        return [_row(r) for r in self.db.execute(
            "SELECT * FROM rows WHERE (?='' OR role=?) AND (?='' OR kind=?)"
            " AND (?=1 OR gone='') ORDER BY ts, id",
            (role, role, kind, kind, int(gone)))]


    def block(self, roles: str | Sequence[str], query: str, room: int, *,
              pin_share: float = PIN_SHARE, fmt: Callable[[Row], str] = line,
              more: str = "(+%d live rows past this budget.)") -> str:
        """A memory section from `roles`' live rows, at most `room` chars: pinned=2
        rows newest first (up to `pin_share` of room), then the rest in `query`'s
        recall order, the unranked newest first; `more` % the count left out."""
        roles = (roles,) if isinstance(roles, str) else tuple(roles)
        live = sorted((r for x in roles for r in self.list(x)),
                      key=lambda r: (r.ts, r.id), reverse=True)
        rest = {r.id: r for r in live if r.pinned != 2}
        hits = [r.id for r in self.recall(roles, query, k=len(live), floor=0, gate=0)
                ] if query and rest else []
        out: list[str] = []
        for group, cap in (([r for r in live if r.pinned == 2], room * pin_share), ([
                rest[i] for i in hits if i in rest] + [r for i, r in rest.items()
                                                      if i not in hits], room)):
            for r in group:
                got = fmt(r)
                if len("\n".join(out + [got])) < cap:     # too long: try the next
                    out.append(got)
        left = len(live) - len(out)
        return "\n".join(out + [more % left] * bool(left))

def llm_rerank(query: str, rows: Rows, llm: Llm, timeout: float = 20.0) -> Rows:
    """Ask llm which numbered candidates fit; failure/timeout/no pick keeps the rank."""
    if not rows:
        return rows
    cands = "\n".join("[%d] %s" % (n, r.text) for n, r in enumerate(rows, 1))
    prompt = ("Query: %s\n\n%s\n\nReply with the numbers of the candidates relevant"
              " to the query, best first, comma separated, or `none`." % (query, cands))
    try:
        ans = str(POOL.submit(llm, prompt).result(timeout))
    except Exception:  # noqa: BLE001 -- TimeoutError included: basic rank stands
        return rows
    if ans.strip().lower().startswith("none"):
        return []
    picks = list(dict.fromkeys(int(n) for n in re.findall(r"\d+", ans)
                               if 1 <= int(n) <= len(rows)))
    return [rows[n - 1] for n in picks] or rows


def centred(mat: np.ndarray, q: np.ndarray, has: np.ndarray,
            k: float = 50) -> np.ndarray:
    """Cosine minus the rows' shared direction (their mean, shrunk by n/(n+k) so a
    small store keeps raw cosine): a look-alike crowd stops outscoring the answer."""
    mu = mat.sum(0) / (int(has.sum()) + k)   # rows without a vector are zero rows
    c, cq = (mat - mu) * has[:, None], q - mu
    return np.asarray(c @ cq / np.maximum(((c * c).sum(1) * (cq @ cq)) ** .5, 1e-9))


class _View:
    """A recall's cached rows: texts, unit vectors (grown by doubling), BM25, days."""

    def __init__(self, logn: int | None, want: int = DIM) -> None:
        self.logn, self.top, self.dim, self.want = logn, 0, 0, want
        self.stamp: tuple[Any, ...] = ()
        self.rows: Rows = []
        self.mat = np.zeros((0, 0), np.float32)
        self.has, self.days = np.zeros(0, bool), np.zeros(0)
        self.idx = Index([])

    def extend(self, raw: list[sqlite3.Row]) -> None:
        """Append rows read in rowid order."""
        if not raw:
            return
        vecs, n = [decode(r["vec"], self.want) for r in raw], len(self.rows)
        self.dim = self.dim or next((len(x) for x in vecs if x is not None), 0)
        if n + len(raw) > len(self.mat) or self.mat.shape[1] != self.dim:
            grown = np.zeros((2 * (n + len(raw)), self.dim), np.float32)
            grown[:n] = self.mat[:n] if self.mat.shape[1] == self.dim else 0
            self.mat = grown
        ok = [x is not None and len(x) == self.dim for x in vecs]
        for j, x in enumerate(vecs):
            if ok[j]:
                self.mat[n + j] = x
        self.rows += [_row(r) for r in raw]
        self.has = np.concatenate([self.has, ok])
        self.days = np.concatenate([self.days, [day(r["ts"]) for r in raw]])
        self.idx.add([r["text"] for r in raw])
        self.top = raw[-1]["rowid"]


open = Store  # noqa: A001 -- store.open(path, embed): create if needed


# ingest: facts, lessons and traps from structured turns into the store. A fact is
# kept only when its quote is verbatim in a USER turn, matched by turn id.
Turn = tuple[str, str, str]   # (id, speaker, text); the caller strips private turns

KINDS = {
    "fact": "fact = a lasting thing {user} said about themselves, their life or wishes."
            ' MUST include "turn": the id of THEIR turn it came from, and "quote": their'
            " exact words, copied character for character from that turn.",
    "lesson": "lesson = what this agent should do differently, or again, next time"
              " (learned from retries, failures, wasted steps).",
    "trap": "trap = one specific pitfall to avoid (a command, file, setting or step"
            " that went wrong).",
}
ASK = """You save memories from a work transcript. Extract ONLY these kinds:
{kinds}

Output rules:
- One JSON object per line, nothing else: {{"kind": "{first}", "text": "..."{quote}}}
- "text" is one short sentence, at most 200 characters.
- Skip guesses, status updates, passwords, keys and other secrets.
- If nothing is worth keeping for months, output nothing at all.
- A fact that makes a known memory false adds "replaces": "<its id>".

TRANSCRIPT, one turn per line as [id] speaker: text
{transcript}
"""


def squash(s: str) -> str:
    """Whitespace collapsed to single spaces, for the quote receipt."""
    return " ".join(s.split())


def prompt(turns: Sequence[Turn], kinds: Sequence[str], user: str = "User") -> str:
    """The one extraction prompt, naming only the asked kinds."""
    ks = [k for k in kinds if k in KINDS]
    return ASK.format(kinds="\n".join("- " + KINDS[k].format(user=user) for k in ks),
                      first=ks[0] if ks else "", quote=', "turn": "...", "quote": "..."'
                      if "fact" in ks else "", transcript="\n".join(
                          "[%s] %s: %s" % t for t in turns))


def parse(line: str) -> dict[str, Any] | None:
    """The `{...}` slice of a line as a dict, or None."""
    try:
        got = json.loads(line[line.index("{"):line.rindex("}") + 1])
    except ValueError:
        return None
    return got if isinstance(got, dict) else None


def ingest(store: Store, role: str, turns: Sequence[Turn], llm: Callable[[str], str],
           *, kinds: Sequence[str] = ("fact", "lesson", "trap"), user: str = "User",
           ts: str = "", meta: dict[str, Any] | None = None) -> list[str]:
    """Ask llm for memories, keep receipted facts + asked kinds (`meta` stamped on
    the non-facts, a trap pinned), retire the replaced."""
    old = {r.id: r.text for r in store.recall(role, " ".join(t for _, w, t in turns
           if w.strip().lower() == user.lower()), kinds=("fact",), k=8, gate=0)}
    known = [("known", "memory", " | ".join(map("%s: %s".__mod__, old.items())))]
    try:
        said = llm(prompt(known * bool(old) + list(turns), kinds, user))
    except Exception:  # noqa: BLE001 -- memory must never break the caller
        return []
    theirs, ids = {str(i): squash(t) for i, who, t in turns
                if who.strip().lower() == user.lower()}, []
    for line in str(said).splitlines():
        got = parse(line) or {}
        kind, text = got.get("kind"), str(got.get("text") or "").strip()[:400]
        if kind not in kinds or kind not in KINDS or not text:
            continue
        src, quote = str(got.get("turn") or "").strip("[] "), squash(str(
            got.get("quote") or ""))
        if kind == "fact" and not (len(quote) >= 8 and quote in theirs.get(src, "")):
            continue
        ids.append(store.add(role, text, kind, meta={"quote": quote, "turn": src}
                             if kind == "fact" else meta, ts=ts, pinned=kind == "trap"))
        if kind == "fact" and str(got.get("replaces")) in old:
            store.update(str(got["replaces"]), role, by="ingest", why=text, gone=now())
    return ids
