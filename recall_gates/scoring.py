"""Lexical channel: tf-idf cosine with the weighting used by the recall-v1 plugin."""
import math
import re
from collections import Counter

import numpy as np
import scipy.sparse as sp

LATIN = re.compile(r"[a-z][a-z0-9_+#.-]*[a-z0-9]|[0-9]{3,}")
CJK_RUN = re.compile(r"[㐀-鿿豈-﫿]+")


def terms(text):
    """Latin words of two or more characters, numbers of three or more digits, and CJK bigrams."""
    s = str(text).lower()
    out = [a + b for run in CJK_RUN.findall(s) for a, b in zip(run, run[1:])]
    return out + [m for m in LATIN.findall(s) if len(m) >= 2]


class TfidfScorer:
    """Weight (1 + ln n) * ln(1 + (D + 1) / (df + 0.5)); score = cosine of weight vectors."""

    def __init__(self, documents):
        self.df = Counter()
        for d in documents:
            self.df.update(set(terms(d)))
        self.D = len(documents)

    def vector(self, text):
        tf = Counter(terms(text))
        vec = {t: (1 + math.log(n)) * math.log(1 + (self.D + 1) / (self.df.get(t, 0) + 0.5)) for t, n in tf.items()}
        norm = math.sqrt(sum(w * w for w in vec.values())) or 1.0
        return {t: w / norm for t, w in vec.items()}

    def matrix(self, texts, vocab):
        """Weight vectors as (row, column, value) triplets, one row per text; vocab maps terms to columns and grows as needed."""
        rows, cols, vals = [], [], []
        for r, text in enumerate(texts):
            vec = self.vector(text)
            for t, w in vec.items():
                rows.append(r); cols.append(vocab.setdefault(t, len(vocab))); vals.append(w)
        return rows, cols, vals

    def scores(self, cues, items):
        """Return (cosine, shared-term count), each shaped (len(cues), len(items))."""
        vocab = {}
        cq, ci = self.matrix(cues, vocab), self.matrix(items, vocab)
        shape = lambda n: (n, len(vocab))
        q = sp.csr_matrix((cq[2], (cq[0], cq[1])), shape=shape(len(cues)), dtype=np.float64)
        v = sp.csr_matrix((ci[2], (ci[0], ci[1])), shape=shape(len(items)), dtype=np.float64)
        qb, vb = q.copy(), v.copy()
        qb.data[:] = 1; vb.data[:] = 1
        sim = (q @ v.T).toarray().astype(np.float32)
        shared = (qb @ vb.T).toarray().astype(np.int16)
        return sim, shared
