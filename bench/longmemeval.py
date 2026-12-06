"""LongMemEval_s retrieval bench for recall-memory, with optional answer accuracy.

Rebuilds a seeded, stratified 200-question sample of the non-abstention
questions (seed 1206 for the first 120, seed 12062 for 80 more). Per question:
a fresh in-memory store, every haystack turn added in order, one warm-up
search, then a timed `search(question, 10)`. Recall counts a hit when any
retrieved turn comes from a gold (answer) session.

    python bench/longmemeval.py --data longmemeval_s_cleaned.json --shard 0/4
    python bench/longmemeval.py --summary --out 'bench/results*.jsonl'
    python bench/longmemeval.py --data longmemeval_s_cleaned.json --qa

`--qa` needs the `anthropic` package and ANTHROPIC_API_KEY."""

import argparse
import collections
import datetime
import glob
import json
import os
import random
import statistics
import sys
import time
from typing import Any

FIRST, SEED1, SEED2 = 120, 1206, 12062


def iso(s: str) -> str:
    return datetime.datetime.strptime(s[:10] + s[-6:], "%Y/%m/%d %H:%M").strftime(
        "%Y-%m-%dT%H:%M:%SZ")


def _alloc(by: dict[str, list[Any]], n: int, total: int) -> dict[str, int]:
    """Proportional allocation of `n` over types, largest remainder."""
    quota = {t: n * len(v) / total for t, v in by.items()}
    alloc = {t: int(q) for t, q in quota.items()}
    for t in sorted(quota, key=lambda t: -(quota[t] - alloc[t]))[:n - sum(alloc.values())]:
        alloc[t] += 1
    return alloc


def sample(data: list[dict[str, Any]], n: int = 200) -> list[dict[str, Any]]:
    """The seeded sample, in order: first 120 at seed 1206, then the rest at
    seed 12062, stratified so the totals match an `n` allocation."""
    d = [x for x in data if not x["question_id"].endswith("_abs")]
    by: dict[str, list[Any]] = collections.defaultdict(list)
    for x in d:
        by[x["question_type"]].append(x)
    first = min(n, FIRST)
    rng = random.Random(SEED1)
    shuf = {t: list(v) for t, v in by.items()}
    for t in shuf:
        rng.shuffle(shuf[t])
    alloc = _alloc(by, first, len(d))
    pick: list[dict[str, Any]] = []
    for t in sorted(shuf):
        pick += shuf[t][:alloc[t]]
    rng.shuffle(pick)
    if n <= first:
        return pick
    seen = {x["question_id"] for x in pick}
    alloc = _alloc(by, n, len(d))
    cnt = collections.Counter(x["question_type"] for x in pick)
    rng = random.Random(SEED2)
    more: list[dict[str, Any]] = []
    for t in sorted(by):
        rest = [x for x in by[t] if x["question_id"] not in seen]
        rng.shuffle(rest)
        more += rest[:max(0, alloc[t] - cnt[t])]
    rng.shuffle(more)
    assert len(more) == n - len(pick), (len(more), alloc, cnt)
    return pick + more


def turns(x: dict[str, Any]) -> list[dict[str, Any]]:
    """Every haystack turn, uid numbered from 1 across sessions in order."""
    out, u = [], 0
    for sid, date, sess in zip(x["haystack_session_ids"], x["haystack_dates"],
                               x["haystack_sessions"]):
        for t in sess:
            u += 1
            out.append({"uid": u, "sid": sid, "role": t["role"], "ts": iso(date),
                        "text": t["content"]})
    return out


def run_one(x: dict[str, Any]) -> dict[str, Any]:
    try:
        from recall_memory import Memory
    except ImportError:  # run from a source checkout without installing
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
        from recall_memory import Memory

    T = turns(x)
    gold = sorted(set(x["answer_session_ids"]))
    t0 = time.time()
    with Memory(":memory:") as m:
        ids = m.add_many({"text": t["text"], "role": t["role"], "ts": t["ts"]} for t in T)
        assert ids == [t["uid"] for t in T], "ids must be 1..n on a fresh store"
        m.search("warm up")
        ingest = time.time() - t0
        t = time.perf_counter()
        hits = m.search(x["question"], 10)
        ms = (time.perf_counter() - t) * 1000
    top = [h.id for h in hits]
    sid = {t["uid"]: t["sid"] for t in T}
    sids = [sid[u] for u in top]
    return {"qid": x["question_id"], "type": x["question_type"], "ids": top, "sids": sids,
            "ms": ms, "ingest_s": round(ingest, 1), "gold_sessions": gold,
            "any5": any(s in gold for s in sids[:5]), "any10": any(s in gold for s in sids)}


def read_rows(pattern: str) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for f in sorted(glob.glob(pattern)):
        with open(f) as fh:
            for line in fh:
                if line.strip():
                    r = json.loads(line)
                    out[r["qid"]] = r
    return out


def summary(pattern: str) -> None:
    R = list(read_rows(pattern).values())
    if not R:
        sys.exit("no rows in %s" % pattern)
    n = len(R)
    print("questions %d" % n)
    print("R@5  (any gold session) %.1f%%" % (100 * sum(r["any5"] for r in R) / n))
    print("R@10 (any gold session) %.1f%%" % (100 * sum(r["any10"] for r in R) / n))
    print("median search ms %.1f" % statistics.median(r["ms"] for r in R))


# --- answer accuracy (optional) ----------------------------------------------
# The answer prompt, and the LongMemEval judge prompts (evaluate_qa.py wording).

K, CAP, ROUNDS = 5, 3000, 3
ANS = ("Below are memories retrieved from the user's past chat sessions with an assistant, each with its "
       "session date. Today is {qdate}.\n\nMEMORIES:\n{ctx}\n\nQUESTION: {q}\n\nAnswer the question using the "
       "memories. Be concise (one or two sentences). If they do not contain the answer, say you don't know.")
BASE = ("I will give you a question, a correct answer, and a response from a model. Please answer yes if the "
        "response contains the correct answer. Otherwise, answer no. If the response is equivalent to the correct "
        "answer or contains all the intermediate steps to get the correct answer, you should also answer yes. If "
        "the response only contains a subset of the information required by the answer, answer no. ")
EXTRA = {"temporal-reasoning": "In addition, do not penalize off-by-one errors for the number of days. If the "
         "question asks for the number of days/weeks/months, etc., and the model makes off-by-one errors (e.g., "
         "predicting 19 days when the answer is 18), the model's response is still correct. ",
         "knowledge-update": "If the response contains some previous information along with an updated answer, "
         "the response should be considered as correct as long as the updated answer is the required answer. "}
TAIL = "\n\nQuestion: {q}\n\nCorrect Answer: {a}\n\nModel Response: {r}\n\nIs the model response correct? Answer yes or no only."
PREF = ("I will give you a question, a rubric for desired personalized response, and a response from a model. "
        "Please answer yes if the response satisfies the desired response. Otherwise, answer no. The model does "
        "not need to reflect all the points in the rubric. The response is correct as long as it recalls and "
        "utilizes the user's personal information correctly.\n\nQuestion: {q}\n\nRubric: {a}\n\nModel Response: "
        "{r}\n\nIs the model response correct? Answer yes or no only.")


def qa(data: list[dict[str, Any]], pattern: str, out: str, model: str) -> None:
    import anthropic

    client = anthropic.Anthropic()

    def llm(prompt: str) -> tuple[str, int]:
        msg = client.messages.create(model=model, max_tokens=512,
                                     system="You are a careful assistant.",
                                     messages=[{"role": "user", "content": prompt}])
        return "".join(b.text for b in msg.content if b.type == "text"), msg.usage.input_tokens

    X = {x["question_id"]: x for x in data}
    R = read_rows(pattern)
    done = read_rows(out)
    for qid, r in R.items():
        if qid in done:
            continue
        x = X[qid]
        T = {t["uid"]: t for t in turns(x)}
        ctx = "\n\n".join("(%d) [%s] %s: %s" % (k + 1, T[u]["ts"][:10], T[u]["role"],
                                                T[u]["text"][:CAP])
                          for k, u in enumerate(r["ids"][:K]))
        jp = PREF if x["question_type"] == "single-session-preference" else (
            BASE + EXTRA.get(x["question_type"], "") + TAIL)
        rounds = []
        for _ in range(ROUNDS):
            resp, tok = llm(ANS.format(qdate=iso(x["question_date"])[:10], ctx=ctx, q=x["question"]))
            verdict, _ = llm(jp.format(q=x["question"], a=x["answer"], r=resp))
            rounds.append({"answer": resp, "correct": verdict.strip().lower().startswith("yes"),
                           "prompt_tokens": tok})
        row = {"qid": qid, "type": x["question_type"], "gold": str(x["answer"]), "rounds": rounds,
               "acc": sum(z["correct"] for z in rounds) / ROUNDS}
        with open(out, "a") as o:
            o.write(json.dumps(row) + "\n")
        done[qid] = row
        print(qid, row["acc"], flush=True)
    if done:
        accs = [z["acc"] for z in done.values()]
        toks = [z["prompt_tokens"] for d in done.values() for z in d["rounds"]]
        print("questions %d  accuracy %.1f%% (mean of %d rounds)  median answer prompt tokens %d"
              % (len(accs), 100 * statistics.mean(accs), ROUNDS, statistics.median(toks)))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", help="longmemeval_s_cleaned.json")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--out", default="bench/results.jsonl",
                    help="results file (a glob for --summary and --qa)")
    ap.add_argument("--shard", default="0/1", help="i/n: run every n-th question from i")
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--qa", action="store_true", help="answer + judge with Claude")
    ap.add_argument("--qa-out", default="bench/qa.jsonl")
    ap.add_argument("--model", default="claude-haiku-4-5")
    a = ap.parse_args()
    if a.summary:
        summary(a.out)
        return
    if not a.data:
        ap.error("--data is required")
    with open(a.data) as f:
        data = json.load(f)
    if a.qa:
        if not os.environ.get("ANTHROPIC_API_KEY"):
            sys.exit("--qa needs ANTHROPIC_API_KEY")
        qa(data, a.out, a.qa_out, a.model)
        return
    i, n = map(int, a.shard.split("/"))
    done = read_rows(a.out) if os.path.exists(a.out) else {}
    for k, x in enumerate(sample(data, a.n)):
        if k % n != i or x["question_id"] in done:
            continue
        r = run_one(x)
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        with open(a.out, "a") as o:
            o.write(json.dumps(r) + "\n")
        print("%s %s any@5=%s %.1f ms (ingest %.0fs)" % (r["qid"], r["type"], r["any5"],
                                                        r["ms"], r["ingest_s"]), flush=True)


if __name__ == "__main__":
    main()
