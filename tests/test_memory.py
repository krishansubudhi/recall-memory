import os
from typing import Any

import numpy as np
import pytest

from recall_memory import Memory, embed
from recall_memory.memory import line

LONG_REPLY = (
    "For the coastal trip I would pack a light rain jacket, two pairs of walking shoes "
    "and a small first aid kit. The ferry leaves the harbour at nine, so plan to arrive "
    "early. Lighthouse tours run every afternoon and the lighthouse cafe serves chowder. "
    "If the weather turns, the maritime museum near the lighthouse is a good backup and "
    "it has a kids room. Tide pools are best at low tide, check the tide table first. "
    "The lighthouse stairs are steep, so bring water and take breaks on the landings. "
    "On the second day, the coastal path north of the village passes three coves and a "
    "seal colony; binoculars help. Lunch options are thin, so pack sandwiches. In the "
    "evening the lighthouse is lit and the view from the cliff bench is worth the walk."
)


def seeded(mem: Memory) -> dict[str, int]:
    return {
        "dog": mem.add("Our dog Biscuit hates thunderstorms and hides under the bed",
                       ts="2025-03-01T10:00:00"),
        "bread": mem.add("I baked rye bread with caraway seeds this weekend",
                         ts="2025-03-02T10:00:00"),
        "trip": mem.add("Planning a coastal trip with a lighthouse visit in May",
                        ts="2025-03-03T10:00:00"),
        "reply": mem.add(LONG_REPLY, role="assistant", ts="2025-03-03T10:01:00"),
    }


def anti_embed(texts: list[str]) -> Any:
    """Every vector points away from the query: no cosine contribution."""
    out = np.zeros((len(texts), 384), np.float32)
    out[:, 0] = [1.0 if "QUERY" in t else -1.0 for t in texts]
    return out


def check_bm25_only() -> None:
    mem = Memory(embed=None)
    ids = seeded(mem)
    assert mem.index().vecs is None
    hits = mem.search("caraway rye bread")
    assert hits[0].id == ids["bread"]
    # Several passages of the reply mention the lighthouse: still one Hit per item.
    hits = mem.search("lighthouse")
    got = [h.id for h in hits]
    assert len(got) == len(set(got))
    assert ids["reply"] in got and ids["trip"] in got
    assert sum(1 for r in mem.index().rows if r["id"] == ids["reply"]) > 1
    full = next(h for h in hits if h.id == ids["reply"])
    assert full.text == LONG_REPLY and full.role == "assistant"


def check_user_boost() -> None:
    text = ("Remember that the lighthouse museum ticket costs twelve and the ferry "
            "ticket costs eight, both bought at the harbour kiosk near the pier")
    mem = Memory(embed=anti_embed)
    user = mem.add(text, ts="2025-04-01T09:00:00")
    reply = mem.add(text, role="assistant", ts="2025-04-01T09:01:00")
    assert mem.index().vecs is not None
    hits = mem.search("QUERY lighthouse museum ticket")
    # The newer passage has the better BM25 rank (recency nudge) and a higher
    # fused score, but the 1.1 user boost puts the user line first.
    assert [h.id for h in hits] == [user, reply]
    assert hits[1].score > hits[0].score


def check_persistence(tmp: str, embedder: Any) -> None:
    path = os.path.join(tmp, "mem.db")
    mem = Memory(path, embed=embedder)
    seeded(mem)
    mem.add("The plumber is coming on Thursday to fix the kitchen sink",
            ts="2025-03-04T08:00:00")
    queries = ["lighthouse trip", "dog storm", "kitchen sink plumber", "bread"]
    before = [[h.id for h in mem.search(q)] for q in queries]
    mem.close()
    again = Memory(path, embed=embedder)
    assert len(again) == 5
    assert [[h.id for h in again.search(q)] for q in queries] == before
    again.close()


def check_auto_recall(embedder: Any) -> None:
    mem = Memory(embed=embedder)
    ids = seeded(mem)
    now = "2025-03-03T12:00:00"
    assert mem.auto_recall("what about stormy weather tomorrow", now=now) == ""
    got = mem.auto_recall("caraway rye bread baked this weekend", now=now)
    assert got.startswith("## Relevant past\n")
    assert "#%d] user: I baked rye bread" % ids["bread"] in got
    assert mem.auto_recall("caraway rye bread baked this weekend", now=now,
                           exclude=[ids["bread"]]) == ""


def test_search_matches_reference(tmp_path: Any, embedder: Any) -> None:
    check_bm25_only()
    check_user_boost()
    check_persistence(str(tmp_path), embedder)
    check_auto_recall(embedder)


def test_short_assistant_sets_context_only(embedder: Any) -> None:
    mem = Memory(embed=embedder)
    mem.add("Which weekend works for the cabin?", role="assistant", ts="2025-05-01T10:00")
    uid = mem.add("The second one", ts="2025-05-01T10:01")
    rows = mem.index().rows
    assert len(rows) == 1 and rows[0]["ctx"] == "Which weekend works for the cabin?"
    assert mem.search("cabin weekend")[0].id == uid
    assert line(rows[0], 300) == (
        "[2025-05-01 10:01 #%d] user: The second one | before: Which weekend works "
        "for the cabin?" % uid)


def test_fact_does_not_age(embedder: Any) -> None:
    mem = Memory(embed=embedder)
    fid = mem.add("Allergic to peanuts and cashews", role="fact", ts="2020-01-01T00:00")
    mem.add("Allergic to peanuts and cashews maybe", ts="2020-01-01T00:00")
    got = mem.auto_recall("allergic to peanuts and cashews", now="2025-01-01")
    assert "#%d] fact:" % fid in got and "maybe" not in got


def test_add_many_get_delete() -> None:
    mem = Memory(embed=None)
    ids = mem.add_many([{"text": "Tomato soup recipe", "meta": {"tag": "food"}},
                        {"text": "Sailing lesson on Sunday", "role": "user", "ts": "2025-06-01"}])
    assert len(mem) == 2
    h = mem.get(ids[0])
    assert h is not None and h.meta == {"tag": "food"}
    assert mem.search("tomato")[0].id == ids[0]
    mem.delete(ids[0])
    assert mem.get(ids[0]) is None and mem.search("tomato") == []


@pytest.mark.skipif(not embed.available(), reason="MiniLM model files not on disk")
def test_real_minilm() -> None:
    mem = Memory()
    ids = seeded(mem)
    assert mem.index().vecs is not None
    assert mem.search("which bread did I bake")[0].id == ids["bread"]
    assert mem.search("pet scared of thunder")[0].id == ids["dog"]
