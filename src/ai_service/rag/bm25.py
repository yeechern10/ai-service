"""Okapi BM25 over an in-memory corpus. Pure: no DB, no network.

The policy corpus is tiny (tens of chunks), so an in-process index is simpler and
more faithful than Postgres full-text ranking (ts_rank is not BM25). The
retriever builds one index per process from the active chunks.
"""

import math
import re
from collections import Counter
from collections.abc import Container, Sequence

# Words, plus dotted clause numbers ("2.1", "7.3") kept whole so a query that
# names a clause matches it lexically.
_TOKEN_RE = re.compile(r"[a-z0-9]+(?:\.[0-9]+)*")

_STOPWORDS_TEXT = """a an and are as at be been but by can could did do does for from had has have
how i if in into is it its me my of on or our so that the their them then there
these they this to was we were what when where which who will with would you your"""
STOPWORDS = frozenset(_STOPWORDS_TEXT.split())


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN_RE.findall(text.lower()) if t not in STOPWORDS]


class BM25Index:
    def __init__(self, docs: Sequence[str], *, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1, self.b = k1, b
        self._tfs = [Counter(tokenize(d)) for d in docs]
        self._lens = [sum(tf.values()) for tf in self._tfs]
        n = len(docs)
        self._avgdl = (sum(self._lens) / n) if n else 0.0
        df: Counter[str] = Counter()
        for tf in self._tfs:
            df.update(tf.keys())
        # Okapi IDF with +1 inside the log so it is never negative.
        self._idf = {t: math.log(1 + (n - d + 0.5) / (d + 0.5)) for t, d in df.items()}

    def __len__(self) -> int:
        return len(self._tfs)

    def scores(self, query: str) -> list[float]:
        terms = [t for t in dict.fromkeys(tokenize(query)) if t in self._idf]
        out = []
        for tf, dl in zip(self._tfs, self._lens, strict=True):
            norm = self.k1 * (1 - self.b + self.b * dl / self._avgdl) if self._avgdl else self.k1
            s = 0.0
            for t in terms:
                f = tf.get(t, 0)
                if f:
                    s += self._idf[t] * f * (self.k1 + 1) / (f + norm)
            out.append(s)
        return out

    def top(
        self, query: str, n: int, *, allowed: Container[int] | None = None
    ) -> list[tuple[int, float]]:
        """Best-first (doc index, score), zero-score docs excluded.

        `allowed` restricts results to those doc indices (IDF still comes from
        the whole corpus)."""
        ranked = sorted(
            (
                (i, s)
                for i, s in enumerate(self.scores(query))
                if s > 0 and (allowed is None or i in allowed)
            ),
            key=lambda x: (-x[1], x[0]),
        )
        return ranked[:n]
