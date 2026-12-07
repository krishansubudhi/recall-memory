"""Contract tests for recall_memory.store: store, recall, rerank, ingest, timing,
f16 vectors, block, and lock-free list."""
import tempfile
import threading
import time
import unittest
import zlib
from collections.abc import Callable

import numpy as np

from recall_memory import embed as embed_mod
from recall_memory import store
from recall_memory.bm25 import words


def embed(texts: list[str]) -> np.ndarray:
    """Deterministic bag-of-words hashed into 64 dims, normalised."""
    out = np.zeros((len(texts), 64), np.float32)
    for n, t in enumerate(texts):
        for w in words(t):
            out[n, zlib.crc32(w.encode()) % 64] += 1
    return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)


class Base(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = self.enterContext(tempfile.TemporaryDirectory())
        self.path = self.tmp + "/m.db"
        self.st = store.open(self.path, embed)
        self.addCleanup(self.st.db.close)


class StoreTest(Base):
    def test_roundtrip_update_log_pins_roles_gone(self) -> None:
        i = self.st.add("chef", "run the linter before shipping", "lesson")
        self.assertEqual(i, "r1")
        self.assertEqual(self.st.add("chef", "budget tea money weekly"), "r2")
        self.assertEqual([r.id for r in self.st.list("chef", "lesson")], ["r1"])
        self.assertTrue(self.st.update(i, "chef", by="dream", why="w", text="ruff"))
        self.assertEqual(self.st.get(i).text, "ruff")  # type: ignore[union-attr]
        log = self.st.log()
        self.assertEqual((log[-1]["by"], log[-1]["before"]["text"]),
                         ("dream", "run the linter before shipping"))
        self.assertFalse(self.st.update("nope", "*", by="x"))
        self.assertFalse(self.st.update(i, "scout", by="x", text="cross-role"))
        for tier in (1, 2):
            p = self.st.add("chef", "never push to main %d" % tier, "rule", pinned=tier)
            self.assertFalse(self.st.update(p, "chef", by="x", gone="t"))
            self.assertTrue(self.st.update(p, "chef", by="x", meta={"a": 1}))
            self.assertTrue(self.st.update(p, "*", by="x", approved=True, pinned=0))
        self.assertTrue(self.st.update(i, "*", by="x", gone="2026-11-25"))
        self.assertNotIn(i, [r.id for r in self.st.list()])
        self.assertIn(i, [r.id for r in self.st.list(gone=True)])

    def test_dedupe_folds_a_twin_but_never_retires_a_pin(self) -> None:
        a = self.st.add("head", "Alex drinks green tea every morning")
        b = self.st.add("head", "alex drinks green tea every morning!")
        self.assertTrue(self.st.get(a).gone)  # type: ignore[union-attr]
        self.assertEqual(self.st.get(b).meta["seen"], 2)  # type: ignore[union-attr]
        other = self.st.add("chef", "Alex drinks green tea every morning")
        self.assertNotEqual(other, b)   # dedupe never crosses roles
        p = self.st.add("head", "never book red eye flights", pinned=1)
        self.assertEqual(self.st.add("head", "Never book red-eye flights."), p)
        got = self.st.get(p) or self.fail()
        self.assertEqual((got.text, got.gone, got.meta["seen"]),
                         ("never book red eye flights", "", 2))


class RecallTest(Base):
    def fill(self, st: store.Store) -> None:
        st.add("chef", "run ruff before committing python code", "lesson")
        st.add("chef", "sqlite busy timeout avoids lock errors", "trap")
        st.add("scout", "run ruff before committing python code quickly", "lesson")
        st.add("chef", "always read the design file first", "lesson", pinned=1)
        for n in range(0 if st.embed else 30):  # BM25-only needs a corpus to clear 4.0
            st.add("chef", "filler note %d about gardening" % n, "note", dedupe=0)

    def test_recall_abstains_under_gate_and_margin(self) -> None:
        for st in (self.st, store.open(self.tmp + "/b.db")):
            self.fill(st)
            hits = st.recall("chef", "ruff python committing")
            self.assertEqual([h.text for h in hits][:1],
                             ["run ruff before committing python code"])
            self.assertTrue(all(h.role == "chef" for h in hits))
            self.assertEqual(st.recall(["chef"], "sqlite lock", kinds=["lesson"]), [])
            self.assertEqual(st.recall("chef", "banana smoothie recipe"), [])
            pinned = st.recall("chef", "ruff python committing", pins=True)
            self.assertEqual(pinned[0].text, "always read the design file first")
            self.assertEqual(len({h.id for h in pinned}), len(pinned))
            writes = st.db.total_changes
            st.recall(["chef", "scout"], "ruff python", pins=True, rerank=lambda p: "1")
            self.assertEqual(st.db.total_changes, writes)   # recall is read-only
        self.assertEqual(self.st.recall("chef", "python zoo", margin=1), [])   # gate
        self.assertTrue(self.st.recall("chef", "python zoo", gate=0, margin=1))

    def test_margin_lets_a_zero_overlap_answer_through_unknowns_abstain(self) -> None:
        facts = ("The user is allergic to shellfish",
                 "The user's car is a blue Honda Civic", "The user's dentist is Rao",
                 "The user runs on Tuesdays", "The user's wife's birthday is March 3")
        qs = {"what does he drive?": (.06, .30, .09, .20, .22),   # MiniLM's c10 cosines
              "Book a table at the seafood grill.": (.29, .10, .22, .15, .12),
              "what is his blood type?": (.28, .29, .27, .26, .25)}   # flat: unknown

        def table(texts: list[str]) -> np.ndarray:   # facts orthogonal, queries mixed
            out = np.zeros((len(texts), 6), np.float32)
            for n, t in enumerate(texts):
                c = qs.get(t) or tuple(float(f == t) for f in facts)
                out[n] = (*c, (1 - sum(x * x for x in c)) ** .5)
            return out
        st = store.open(self.tmp + "/c.db", table)
        for t in facts:
            st.add("u", t)
        st.db.close()
        st = store.open(self.tmp + "/c.db", table)   # restart
        self.addCleanup(st.db.close)
        for q, want in zip(qs, (facts[1], facts[0]), strict=False):   # Civic, allergy
            self.assertEqual(st.recall("u", q, k=1)[0].text, want)
        self.assertEqual(st.recall("u", "what is his blood type?"), [])
        self.assertTrue(st.recall("u", "what is his blood type?", margin=0))

    def test_llm_rerank_and_a_lexical_hit_under_the_cosine_floor_is_cut(self) -> None:
        self.st.add("chef", "the ruff bird is a wading sandpiper", "lesson")
        self.assertEqual(self.st.recall("chef", "ruff linter settings", floor=.3), [])
        self.st.add("chef", "ruff python lint one", "lesson")
        self.st.add("chef", "ruff python lint two extra", "lesson")
        base = [h.id for h in self.st.recall("chef", "ruff python lint", floor=.3)]
        self.assertEqual(len(base), 2)
        def ids(llm: Callable[[str], str], **kw: float) -> list[str]:
            return [h.id for h in self.st.recall("chef", "ruff python lint",
                                                 floor=.3, rerank=llm, **kw)]
        self.assertEqual(ids(lambda p: "2,1"), base[::-1])
        self.assertEqual(ids(lambda p: "hmm"), base)
        self.assertEqual(ids(lambda p: p[len(p) + 1]), base)   # raises
        t = time.perf_counter()
        self.assertEqual(ids(lambda p: time.sleep(2) or "2,1", rerank_s=.1), base)
        self.assertLess(time.perf_counter() - t, 1)   # the hard timeout held

    def test_centred_cosine_lifts_the_one_answer_off_a_crowd(self) -> None:
        mat, q = np.float32([[.8, .6, 0]] * 99 + [[.6, 0, .8]]), [.9, .3, .3]
        cen = store.centred(mat, q, np.ones(100, bool))
        self.assertEqual((int((mat @ q).argmax()), int(cen.argmax())), (0, 99))

    def test_timing_with_a_write_between_recalls(self) -> None:
        vocab, rng = ["w%d" % n for n in range(400)], np.random.default_rng(0)
        for n in range(1000):
            self.st.add("chef", " ".join(rng.choice(vocab, 12)), id="x%d" % n, dedupe=0)
        self.st.recall("chef", "w1 w2 w3")
        view, took = self.st.cache[("chef",), ()], []
        for n in range(20):
            self.st.add("chef", "fresh note %d" % n, dedupe=0)
            t = time.perf_counter()
            self.st.recall("chef", "w%d w%d w%d" % (n, n + 7, n + 40))
            took.append(time.perf_counter() - t)
        self.assertLess(sorted(took)[18], .05)
        self.assertIs(self.st.cache[("chef",), ()], view)   # extended, not rebuilt
        self.assertEqual(self.st.recall("chef", "fresh note 19")[0].text,
                         "fresh note 19")

    def test_typos_are_corrected_and_an_unknown_code_finds_nothing(self) -> None:
        st = store.open(self.tmp + "/b.db")
        for n in range(30):
            st.add("u", "filler note %d about gardening" % n, dedupe=0)
        st.add("u", "the passport name is Arjun Malhotra")
        st.add("u", "car insurance policy CAR-7741-209")
        self.assertEqual(st.recall("u", "pasport nmae", k=1)[0].text,
                         "the passport name is Arjun Malhotra")
        self.assertEqual(len(st.recall("u", "policy CAR-7741-209")), 1)
        self.assertEqual(st.recall("u", "policy CAR-9999-000"), [])
        brief = "Brief 2026-11-25, sha a3ac8dd3, café: what passport name is on file?"
        self.assertIn("Arjun", st.recall("u", brief, k=1)[0].text)   # long: words count


class IngestTest(Base):
    def test_verbatim_fact_quotes_and_a_contradicted_fact_retires(self) -> None:
        fact = '{"kind": "fact", "text": "%s", "turn": "%s", "quote": "%s"}'
        said = "\n".join([fact % ("likes oolong", "t1", "I  like oolong"),
                           fact % ("agent said it", "t2", "I like oolong"),
                           fact % ("wrong turn id", "t3", "I like oolong"),
                           fact % ("hates tea", "t1", "I hate tea"), "{not json",
                           'ok: {"kind": "lesson", "text": "read the design first"}'])
        turns = [("t1", "Alex", "honestly I like\noolong a lot"),
                 ("t2", "assistant", "noted: I like oolong"), ("t3", "alex", "ok")]
        ids = store.ingest(self.st, "head", turns, lambda p: said, ts="2026-11-25",
                           user="Alex")
        rows = self.st.list()
        self.assertEqual([(r.id, r.role, r.kind) for r in rows],
                         [(ids[0], "head", "fact"), (ids[1], "head", "lesson")])
        self.assertEqual(rows[0].meta, {"quote": "I like oolong", "turn": "t1"})
        new = fact[:-1] % ("no oolong", "t1", "honestly I like") + ', "replaces": "r1"}'
        store.ingest(self.st, "head", turns, lambda p: new, user="Alex")
        self.assertTrue(self.st.get(ids[0]).gone and not self.st.get(ids[1]).gone)
        p: list[str] = []
        store.ingest(self.st, "chef", turns, lambda q: p.append(q) or said,
                        kinds=("lesson", "trap"), user="Alex")
        self.assertEqual({r.kind for r in self.st.list("chef")}, {"lesson"})
        self.assertNotIn("fact =", p[0])
        self.assertTrue(p[0].rstrip().endswith("[t3] alex: ok"))
        self.assertEqual(store.ingest(self.st, "head", turns,
                                         lambda q: q[len(q) + 1]), [])


class VectorTest(Base):
    def test_f16_rows_read_back_and_mix_with_f32(self) -> None:
        st = store.open(self.tmp + "/h.db", embed, f16=True, dim=64)
        self.addCleanup(st.db.close)
        a = st.add("u", "sqlite busy timeout avoids lock errors")
        self.assertEqual(len(st.db.execute("SELECT vec FROM rows").fetchone()[0]), 128)
        st.f16 = False
        st.add("u", "green tea every morning with honey")
        self.assertEqual(st.recall("u", "sqlite lock timeout", k=1)[0].id, a)
        v = store.decode(np.float16([.6, .8]).tobytes(), dim=2)
        self.assertEqual(v.dtype, np.float32)
        np.testing.assert_allclose(v, [.6, .8], atol=1e-3)
        self.assertEqual(len(store.decode(np.float32([1] * 384).tobytes())), 384)
        self.assertIsNone(store.decode(None))

    def test_on_embed_hook_is_optional_and_module_level(self) -> None:
        self.assertIsNone(embed_mod.on_embed)


class BlockTest(Base):
    def test_pins_first_then_recall_order_within_room(self) -> None:
        self.st.add("u", "always answer in metric units", "rule", pinned=2,
                    ts="2026-01-01T00:00:00")
        self.st.add("u", "the dentist is on Elm street", ts="2026-01-02T00:00:00",
                    meta={"src": [41, 42]})
        self.st.add("u", "sqlite busy timeout avoids lock errors", "trap",
                    ts="2026-01-03T00:00:00")
        got = self.st.block("u", "dentist street", 1000).splitlines()
        self.assertEqual(got, ["- r1 2026-01-01: always answer in metric units",
                               "- r2 2026-01-02 #41: the dentist is on Elm street",
                               "- r3 2026-01-03: Trap: sqlite busy timeout avoids lock errors"])
        short = self.st.block(("u",), "", 100, more="(+%d more)").splitlines()
        self.assertEqual(short[-1], "(+1 more)")
        self.assertEqual(self.st.block("u", "", 1000, fmt=lambda r: r.id), "r1\nr3\nr2")

    def test_list_under_an_outer_lock_never_deadlocks(self) -> None:
        self.st.add("u", "a row to list")
        outer, got = threading.Lock(), []

        def reader() -> None:
            with outer:
                got.append(len(self.st.list("u")))
        with self.st.lock:   # a writer holds the store lock on another thread
            t = threading.Thread(target=reader)
            t.start()
            t.join(2)
        self.assertEqual(got, [1])


if __name__ == "__main__":
    unittest.main()
