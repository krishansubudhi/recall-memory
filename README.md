# recall-memory

Long-term memory for a personal AI agent, stored in SQLite. `search` fuses BM25 with local MiniLM embeddings run in numpy; `auto_recall` builds a short "relevant past" block for each new message. No paid model calls; numpy is the only dependency.

## Install

```
pip install .
python -m recall_memory.embed fetch
```

`fetch` downloads MiniLM (about 90 MB, pinned revision). Without it, search is BM25 only.

## Quick start

```python
from recall_memory import Memory

m = Memory("memory.db")
m.add("I moved to Lisbon in March", role="user", ts="2026-03-02T10:00:00Z")
m.add("Allergic to peanuts", role="fact")
for hit in m.search("where do I live?", k=5):
    print(hit.id, hit.text)
print(m.auto_recall("can I eat peanuts?"))
```

## Derived-memory store

`recall_memory.store` keeps facts, lessons and traps per role in one SQLite file,
with near-twin dedupe (cosine >= 0.85 or word Jaccard >= 0.7), an audit log,
pins, read-only hybrid recall, and LLM extraction that keeps a fact only when its
quote is verbatim in a user turn. Embedder and LLM are plain callables.

```python
from recall_memory import embed, store

st = store.open("facts.db", embed.embed)          # f16=True stores half-size vectors
st.add("assistant", "Prefers aisle seats on flights", kind="preference")
print([r.text for r in st.recall("assistant", "book a flight")])
print(st.block("assistant", "book a flight", room=2000))   # prompt-ready section
store.ingest(st, "assistant", [("t1", "Sam", "I only drink oolong")], my_llm, user="Sam")
embed.on_embed = lambda tokens: print("embedded", tokens)  # optional usage meter
```

## Benchmark

LongMemEval_s, 200 questions. Method: [bench/README.md](bench/README.md).

| system | answer accuracy | R@5 | R@10 | answer prompt tokens | ms/query |
|---|---|---|---|---|---|
| recall-memory | 57.8% [51.3, 64.2] | 96.5% | 98.5% | 1,415 | 20 |
| MemPalace, raw mode | 60.2% [53.8, 66.3] | 96.0% | 98.5% | 3,010 | 1,462* |
| mem0, infer=False | 51.0% [44.5, 57.3] | 96.5% | 98.0% | 2,684 | 90 |
| mem0, infer=True (n=50, partial) | 57.3% [46.3, 68.0] | 98.0% | 100% | 1,128 | 78 |

On answer accuracy it ties MemPalace and mem0: the differences sit inside the 95% intervals. It finds a right session in its top 5 for 96.5% of questions, searches in about 20 ms, and uses about half MemPalace's prompt tokens.

Caveats:

- A 200-question seeded sample of LongMemEval_s, not all 500.
- Same Haiku answerer and LongMemEval judge prompts for every system, each given its top 5. Accuracy is the mean of 3 rounds; intervals are bootstrap 95% CIs.
- \*MemPalace's time includes rebuilding its index per question, and it hands the model whole sessions.
- mem0 infer=True ran on 50 questions only.
- Retrieval is near ceiling for every system; misses come from reading, not finding.
- The auto-recall reranker ships without weights.

## License

MIT
