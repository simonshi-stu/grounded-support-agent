"""Find the entries closest to a question: BM25, vectors, or both. BM25 needs only the standard library."""
from __future__ import annotations
import math
import re
from collections import Counter

from .rules import MODELS, models_in

# Words that appear almost everywhere. "not", "on" and "off" carry meaning, so they stay.
STOP = set("""a an the and or to of in for with from by at as is are was be been it its this that these those i me my we us our
you your he she they them do does did can could will would should have has had get got how what when where which who why there
if so then than too very please want need""".split())


def tokenize(text: str) -> list[str]:
    """Latin words and numbers are split at spaces; Chinese has none, so it is cut into pairs of characters."""
    out = []
    for w in re.findall(r"[\u4e00-\u9fff]+|[^\W_]+", text.lower()):
        if "\u4e00" <= w[0] <= "\u9fff" and len(w) > 1:
            out += [w[i:i + 2] for i in range(len(w) - 1)]
        elif w not in STOP:
            out.append(w)
    return out


class BM25:
    def __init__(self, docs: dict[str, str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.tf = {i: Counter(tokenize(t)) for i, t in docs.items()}
        self.len = {i: sum(c.values()) for i, c in self.tf.items()}
        self.avg = sum(self.len.values()) / max(len(docs), 1) or 1
        df = Counter(w for c in self.tf.values() for w in c)
        self.idf = {w: math.log(1 + (len(docs) - n + 0.5) / (n + 0.5)) for w, n in df.items()}

    def scores(self, query: str) -> dict[str, float]:
        words = set(tokenize(query))
        return {i: sum(self.idf[w] * c[w] * (self.k1 + 1) / (c[w] + self.k1 * (1 - self.b + self.b * self.len[i] / self.avg))
                       for w in words if w in c) for i, c in self.tf.items()}


class Vectors:
    """E5 expects 'query: ' before questions and 'passage: ' before entries."""

    def __init__(self, docs: dict[str, str], name: str = "intfloat/multilingual-e5-small", encoder=None):
        if encoder is None:
            from sentence_transformers import SentenceTransformer
            encoder = SentenceTransformer(name, device="cpu")
        self.encoder, self.ids = encoder, list(docs)
        self.m = encoder.encode(["passage: " + docs[i] for i in self.ids], normalize_embeddings=True)

    def scores(self, query: str) -> dict[str, float]:
        v = self.encoder.encode(["query: " + query], normalize_embeddings=True)[0]
        return dict(zip(self.ids, (self.m @ v).tolist()))


def rrf(rankings: list[list[str]], k: int = 60) -> list[str]:
    """Merge rankings by position, because BM25 and cosine scores are not on the same scale."""
    s: Counter = Counter()
    for r in rankings:
        for pos, i in enumerate(r, 1):
            s[i] += 1 / (k + pos)
    return sorted(s, key=lambda i: -s[i])


class Retriever:
    def __init__(self, entries: dict[str, tuple[str, str]], engines: list, depth: int = 20):
        self.entries, self.engines, self.depth = entries, engines, depth

    def search(self, query: str, k: int = 5) -> list[str]:
        """If the question names a model, other models are left out so their instructions cannot be mixed in."""
        models = models_in(query) & set(MODELS)
        keep = {i for i, (m, _) in self.entries.items() if not models or m in models or m in ("COMPANY", "PRICE")}
        rankings = []
        for e in self.engines:
            s = e.scores(query)
            rankings.append(sorted((i for i in s if i in keep and s[i] > 0), key=lambda i: -s[i])[:self.depth])
        return (rankings[0] if len(rankings) == 1 else rrf(rankings))[:k]
