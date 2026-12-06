# LongMemEval bench

Measures retrieval (and optionally answer accuracy) of recall-memory on
LongMemEval_s.

## Data

Download `longmemeval_s_cleaned.json` (about 270 MB) from the Hugging Face
dataset `xiaowu0162/longmemeval-cleaned`:

```
curl -LO https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/main/longmemeval_s_cleaned.json
```

Fetch the embedding model first (`python -m recall_memory.embed fetch`).
Without it the bench measures BM25 only.

## The sample

200 of the 470 non-abstention questions, stratified by question type with
largest-remainder allocation. The first 120 are drawn with seed 1206. Then 80
more are drawn with seed 12062, so the type totals match a 200 allocation.
The order is fixed, so `--n 120` gives the first 120.

## Retrieval

Each question gets a fresh in-memory store. Every haystack turn is added in
order, with its role and its session date as the timestamp. After one warm-up
search, `search(question, 10)` is timed. Ingest dominates: embedding the
roughly 500 turns of one haystack takes about 30 s to 5 min per question on a
laptop CPU, depending on load. So run shards in parallel:

```
for i in 0 1 2 3; do
  python bench/longmemeval.py --data longmemeval_s_cleaned.json \
    --out bench/results.$i.jsonl --shard $i/4 &
done; wait
python bench/longmemeval.py --summary --out 'bench/results.*.jsonl'
```

Runs are resumable: questions already in the out file are skipped.

- **R@5 / R@10**: share of questions where any of the top 5 (10) turns comes
  from a gold answer session.
- **median ms**: time of the single `search` call, after ingest and warm-up.

Each result row has the qid, type, top-10 item ids (equal to turn numbers
from 1 across the haystack), their session ids, ms, gold sessions, any@5 and
any@10.

## Answer accuracy (optional)

```
pip install anthropic
export ANTHROPIC_API_KEY=...
python bench/longmemeval.py --data longmemeval_s_cleaned.json \
  --qa --out 'bench/results.*.jsonl' --qa-out bench/qa.jsonl
```

Claude Haiku (`--model`, default `claude-haiku-4-5`) answers from the top 5
turns, each written as `(k) [YYYY-MM-DD] role: text` with text capped at 3000
characters. A second call judges the answer with the LongMemEval judge
prompts (type-specific yes/no). This runs 3 rounds per question; accuracy is
the mean. Cost is 6 short calls per question.
