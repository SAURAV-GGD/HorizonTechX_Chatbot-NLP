"""
Text preprocessing for the FAQ chatbot.

The goal of preprocessing is to turn raw, messy user text into a clean,
normalized list of tokens so that "How do I RESET my Password??" and
"reset password" end up looking almost identical to the matcher.

Pipeline:
    1. Lowercase
    2. Strip punctuation / non-letters
    3. Tokenize on whitespace
    4. Remove very common "stopwords" that carry little meaning
    5. Apply a light stemmer so plurals/verb forms collapse
       (e.g. "orders", "ordering", "ordered" -> "order")

Everything here is pure standard-library Python so it runs anywhere.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Dict, List

# A small, hand-picked English stopword list. These words appear in almost
# every sentence and add noise rather than signal for similarity matching.
STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "if", "while", "is", "are", "was",
    "were", "be", "been", "being", "do", "does", "did", "doing", "to", "of",
    "in", "on", "at", "for", "with", "about", "as", "by", "from", "up", "down",
    "i", "you", "he", "she", "it", "we", "they", "me", "my", "your", "our",
    "this", "that", "these", "those", "am", "can", "could", "would", "should",
    "will", "shall", "may", "might", "must", "have", "has", "had", "how",
    "what", "when", "where", "who", "which", "why", "please", "thanks",
    "thank", "hi", "hello", "hey", "there",
}

# Match runs of ASCII letters. This is intentionally English-only: accents are
# folded away first (see normalize), and non-Latin scripts (e.g. Cyrillic, CJK)
# produce no tokens and therefore route to the chatbot's fallback response.
_WORD_RE = re.compile(r"[a-z]+")


def normalize(text: str) -> str:
    """
    Fold accents, lowercase, and collapse whitespace.

    Accent folding (NFKD + drop combining marks) means "café"/"naïve" become
    "cafe"/"naive" so accented English words still match instead of being split
    at the accented character. Pure-ASCII input is unchanged.
    """
    text = unicodedata.normalize("NFKD", text)
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    return re.sub(r"\s+", " ", text.lower()).strip()


def apply_synonyms(text: str, synonyms: Dict[str, List[str]]) -> str:
    """
    Rewrite every synonym phrase to its canonical word, so "postage" and
    "delivery charge" both read as "shipping" before matching.

    `synonyms` maps canonical -> [phrases]. Whole words only, case-insensitive;
    longer phrases win over shorter ones. The text is normalized first.
    """
    text = normalize(text)
    pairs = sorted(
        ((normalize(p), canon) for canon, phrases in synonyms.items() for p in phrases),
        key=lambda pair: len(pair[0]), reverse=True,
    )
    if not pairs:
        return text
    lookup = dict(pairs)
    pattern = re.compile(r"\b(" + "|".join(re.escape(p) for p, _ in pairs) + r")\b")
    return pattern.sub(lambda m: lookup[m.group(1)], text)


def _stem(token: str) -> str:
    """
    A tiny, rule-based stemmer (a simplified Porter-style suffix stripper).

    It is intentionally conservative: it only trims a few common English
    suffixes and never produces an empty string. This is enough to merge
    most plural/verb variations without pulling in an external NLP library.
    """
    for suffix in ("ing", "edly", "ements", "ement", "ed", "ies",
                   "es", "s", "ly"):
        if token.endswith(suffix) and len(token) - len(suffix) >= 3:
            # Don't treat a trailing "s" as a plural marker when it's part of
            # the root: "address", "status", "analysis", "focus" stay intact.
            # (The len>=3 guard above already ensures len(token) >= 4 here.)
            if suffix == "s" and token[-2] in "siu":
                continue
            base = token[: -len(suffix)]
            # "ies" -> "y" reads more naturally (deliveries -> delivery)
            if suffix == "ies":
                base += "y"
            return base
    return token


def tokenize(text: str) -> List[str]:
    """Split normalized text into a list of word tokens."""
    return _WORD_RE.findall(normalize(text))


def preprocess(text: str, *, remove_stopwords: bool = True,
               stem: bool = True) -> List[str]:
    """
    Full preprocessing pipeline. Returns a list of cleaned tokens.

    Args:
        text: raw input string.
        remove_stopwords: drop common low-signal words.
        stem: collapse word variants to a common base.
    """
    tokens = tokenize(text)
    if remove_stopwords:
        tokens = [t for t in tokens if t not in STOPWORDS]
    if stem:
        tokens = [_stem(t) for t in tokens]
    # Drop anything that became empty/too short after stemming.
    return [t for t in tokens if len(t) > 1]
