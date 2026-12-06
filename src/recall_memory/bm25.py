"""BM25 and fusion: words, codes, jaccard, Index (incremental, typo-tolerant), rrf."""

import difflib
import math
import re
from collections import Counter

WORD = re.compile(r"[a-z0-9]+")
CODE = re.compile(r"\b(?=[\w-]*\d)(?=[\w-]*[a-z-])[a-z0-9]+(?:-[a-z0-9]+)+\b|"
                  r"\b(?=\w*\d)(?=\w*[a-z])[a-z0-9]{5,}\b")
STOP = frozenset(WORD.findall(
    "the a an and or but of to in on at for with from by is are was were be been "
    "it its this that these those as not no do does did has have had he she they his "
    "them their there what which who when where why how can could should would "
    "will you your me my we our us am so if then than also about into just only him"))


def words(text: str) -> list[str]:
    """Lowercased content words, crudely de-pluralised."""
    out = []
    for w in WORD.findall(str(text).lower().replace("'s", "")):
        if w not in STOP and len(w) > 1:
            out.append(w[:-1] if len(w) > 4 and w.endswith("s") else w)
    return out


def codes(text: str) -> set[str]:
    """Identifier-like tokens (CAR-7741-209, 93KQ77ZP), lowercased."""
    return set(CODE.findall(str(text).lower()))


def jaccard(a: set[str], b: set[str]) -> float:
    """Set overlap over union, 0 when either is empty."""
    return len(a & b) / len(a | b) if a and b else 0.0


class Index:
    """BM25 (k1 1.2, b .75) over texts with posting lists; `add` appends."""

    def __init__(self, texts: list[str]) -> None:
        self.toks: list[list[str]] = []
        self.tf: list[Counter[str]] = []
        self.df: Counter[str] = Counter()
        self.post: dict[str, list[int]] = {}
        self.add(texts)

    def add(self, texts: list[str]) -> None:
        """Index more texts, numbered after the ones already in."""
        for t in texts:
            self.toks.append(words(t))
            self.tf.append(Counter(self.toks[-1]))
            for w in self.tf[-1]:
                self.df[w] += 1
                self.post.setdefault(w, []).append(len(self.tf) - 1)
        self.avg = sum(map(len, self.toks)) / max(1, len(self.toks))

    def fix(self, w: str) -> str:
        """A word the index lacks, mapped to its closest indexed spelling."""
        if w in self.df or len(w) < 4:
            return w
        near = [v for v in self.post if abs(len(v) - len(w)) < 3 and v[0] == w[0]]
        return (difflib.get_close_matches(w, near, 1, .75) or [w])[0]

    def score(self, query: str) -> list[tuple[float, int]]:
        """(score, index) pairs, best first; misspelt query words are corrected."""
        n = len(self.toks)
        idf = {w: math.log(1 + (n - self.df[w] + .5) / (self.df[w] + .5))
               for w in {self.fix(w) for w in words(query)} if w in self.df}
        out = []
        for i in {i for w in idf for i in self.post[w]}:
            tf, d = self.tf[i], 1.2 * (.25 + .75 * len(self.toks[i]) / self.avg)
            s = sum(idf[w] * tf[w] * 2.2 / (tf[w] + d) for w in tf.keys() & idf)
            out.append((s, i))
        return sorted(out, reverse=True)


def rrf(*ranked: list[int], k: int = 60) -> dict[int, float]:
    """Reciprocal rank fusion of ranked index lists."""
    out: dict[int, float] = {}
    for lst in ranked:
        for r, i in enumerate(lst):
            out[i] = out.get(i, 0.0) + 1 / (k + r + 1)
    return out
