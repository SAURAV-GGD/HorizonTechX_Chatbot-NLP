"""
TF-IDF + cosine-similarity matching engine (pure Python, no dependencies).

Why build this by hand instead of using scikit-learn?
  * It runs anywhere, including on brand-new Python versions where compiled
    ML wheels may not exist yet.
  * For an FAQ knowledge base of a few dozen entries, a hand-rolled TF-IDF
    is both fast enough and far easier to understand and explain.

Core idea
---------
1. Each FAQ entry is a "document". We convert every document into a vector
   where each dimension is a word and the value is its TF-IDF weight.
2. TF  (term frequency)        -> how often a word appears in THIS document.
3. IDF (inverse document freq) -> how rare a word is across ALL documents.
   Rare, specific words ("refund", "warranty") get more weight than common
   ones ("how", "do") which appear everywhere.
4. To answer a user, we vectorize their message the same way and pick the
   document with the highest cosine similarity (angle between vectors).
"""

from __future__ import annotations

import difflib
import math
from collections import Counter
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from .preprocess import preprocess

# A "sparse vector": maps a term -> weight. Terms with zero weight are simply
# absent, which keeps memory and dot products tiny.
Vector = Dict[str, float]


class TfidfMatcher:
    """Index a set of documents and rank them against a query by cosine similarity."""

    # Words shorter than this are never typo-corrected ("ord" is too ambiguous).
    MIN_FUZZY_LEN = 4

    def __init__(self, tokenizer: Callable[[str], List[str]] = preprocess,
                 sublinear_tf: bool = True,
                 fuzzy_cutoff: Optional[float] = 0.8) -> None:
        """
        Args:
            tokenizer: function turning a raw string into a list of tokens.
            sublinear_tf: if True use 1 + log(count) instead of the raw count,
                so a word appearing 10 times isn't treated as 10x as important.
            fuzzy_cutoff: typo tolerance. A query word not in the vocabulary is
                mapped to the closest known word when their similarity
                (difflib ratio, 0-1) is at least this. None turns it off.
        """
        self.tokenizer = tokenizer
        self.sublinear_tf = sublinear_tf
        self.fuzzy_cutoff = fuzzy_cutoff
        self._vocab: List[str] = []
        self._idf: Vector = {}
        self._doc_vectors: List[Vector] = []
        self._fitted = False

    # ------------------------------------------------------------------ #
    # Fitting
    # ------------------------------------------------------------------ #
    def fit(self, documents: Sequence[str]) -> "TfidfMatcher":
        """Learn the vocabulary + IDF weights and pre-compute document vectors."""
        tokenized_docs = [self.tokenizer(doc) for doc in documents]
        self._idf = self._compute_idf(tokenized_docs)
        self._vocab = sorted(self._idf)
        self._doc_vectors = [
            self._to_vector(tokens) for tokens in tokenized_docs
        ]
        self._fitted = True
        return self

    def _compute_idf(self, tokenized_docs: Sequence[List[str]]) -> Vector:
        """
        Smoothed IDF (same formula scikit-learn uses by default):

            idf(t) = log((1 + N) / (1 + df(t))) + 1

        The +1 smoothing avoids division by zero and stops any term from
        ever getting a zero weight.
        """
        n_docs = len(tokenized_docs)
        doc_freq: Counter = Counter()
        for tokens in tokenized_docs:
            for term in set(tokens):  # set() -> count each term once per doc
                doc_freq[term] += 1
        return {
            term: math.log((1 + n_docs) / (1 + df)) + 1.0
            for term, df in doc_freq.items()
        }

    # ------------------------------------------------------------------ #
    # Vectorization
    # ------------------------------------------------------------------ #
    def _to_vector(self, tokens: List[str]) -> Vector:
        """Turn a token list into an L2-normalized TF-IDF vector."""
        if not tokens:
            return {}

        counts = Counter(tokens)
        vec: Vector = {}
        for term, count in counts.items():
            tf = (1.0 + math.log(count)) if self.sublinear_tf else float(count)
            idf = self._idf.get(term)
            if idf is not None:
                vec[term] = vec.get(term, 0.0) + tf * idf
                continue
            # Unknown term: maybe a typo of a known one ("pasword").
            fixed, ratio = self._closest_term(term)
            if fixed is None:
                continue  # never seen during fit() and nothing close: skip it.
            weight = tf * self._idf[fixed]
            vec[fixed] = vec.get(fixed, 0.0) + weight * ratio
            # The part of the typo that didn't match stays in the norm under a
            # key no document has, so a corrected word scores a bit lower than
            # the exact word (for a one-word query the score drops by `ratio`).
            vec["\0" + term] = weight * math.sqrt(1.0 - ratio * ratio)

        return self._l2_normalize(vec)

    def _closest_term(self, term: str) -> Tuple[Optional[str], float]:
        """Best fuzzy match for `term` in the vocabulary, or (None, 0)."""
        if self.fuzzy_cutoff is None or len(term) < self.MIN_FUZZY_LEN:
            return None, 0.0
        match = difflib.get_close_matches(term, self._vocab, n=1,
                                          cutoff=self.fuzzy_cutoff)
        if not match:
            return None, 0.0
        return match[0], difflib.SequenceMatcher(None, term, match[0]).ratio()

    @staticmethod
    def _l2_normalize(vec: Vector) -> Vector:
        """
        Scale the vector to unit length. After this, the cosine similarity
        between two vectors is just their dot product, which is cheap.
        """
        norm = math.sqrt(sum(w * w for w in vec.values()))
        if norm == 0:
            return vec
        return {term: w / norm for term, w in vec.items()}

    # ------------------------------------------------------------------ #
    # Querying
    # ------------------------------------------------------------------ #
    @staticmethod
    def cosine_similarity(a: Vector, b: Vector) -> float:
        """Dot product of two L2-normalized sparse vectors = cosine similarity."""
        # Iterate over the smaller vector for speed.
        if len(a) > len(b):
            a, b = b, a
        return sum(weight * b.get(term, 0.0) for term, weight in a.items())

    def transform(self, text: str) -> Vector:
        """Vectorize an arbitrary query string using the learned IDF weights."""
        self._check_fitted()
        return self._to_vector(self.tokenizer(text))

    def query(self, text: str, top_k: int = 1) -> List[Tuple[int, float]]:
        """
        Rank all indexed documents against `text`.

        Returns a list of (document_index, similarity_score) sorted from
        most to least similar, truncated to top_k.
        """
        self._check_fitted()
        query_vec = self.transform(text)
        if not query_vec:
            return []

        scored = [
            (i, self.cosine_similarity(query_vec, doc_vec))
            for i, doc_vec in enumerate(self._doc_vectors)
        ]
        scored.sort(key=lambda pair: pair[1], reverse=True)
        return scored[:top_k]

    # ------------------------------------------------------------------ #
    # Internals
    # ------------------------------------------------------------------ #
    def _check_fitted(self) -> None:
        if not self._fitted:
            raise RuntimeError("TfidfMatcher must be fit() before querying.")

    @property
    def vocabulary_size(self) -> int:
        return len(self._idf)
