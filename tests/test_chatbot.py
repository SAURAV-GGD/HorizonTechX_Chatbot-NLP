"""
Tests for the FAQ chatbot.

These run with pytest (`pytest -q`) OR standalone (`python tests/test_chatbot.py`)
so you don't strictly need pytest installed to check the project works.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Make the project root importable when run directly.
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from faq_chatbot import FAQChatbot, TfidfMatcher  # noqa: E402
from faq_chatbot.preprocess import preprocess  # noqa: E402

FAQS = ROOT / "data" / "faqs.json"


# ---------------------------------------------------------------------- #
# Preprocessing
# ---------------------------------------------------------------------- #
def test_preprocess_lowercases_and_strips_punctuation():
    assert preprocess("How do I RESET my Password??") == ["reset", "password"]


def test_preprocess_removes_stopwords():
    tokens = preprocess("what are your business hours")
    # Stopwords ("what", "are", "your") are dropped; content words survive.
    assert "what" not in tokens and "are" not in tokens and "your" not in tokens
    assert "hour" in tokens  # "hours" -> "hour" after stemming


def test_preprocess_stems_plurals():
    # "orders" and "order" should collapse to the same stem.
    assert preprocess("orders")[0] == preprocess("order")[0]


def test_preprocess_handles_empty():
    assert preprocess("") == []
    assert preprocess("   ?!  ") == []


# ---------------------------------------------------------------------- #
# Engine
# ---------------------------------------------------------------------- #
def test_engine_identical_text_scores_high():
    m = TfidfMatcher().fit(["how to track my order", "what is the return policy"])
    (idx, score), = m.query("how to track my order", top_k=1)
    assert idx == 0
    assert score > 0.9


def test_engine_unrelated_query_scores_low():
    m = TfidfMatcher().fit(["how to track my order", "return policy refund"])
    ranked = m.query("quantum physics homework", top_k=1)
    # Either no overlap at all (empty) or a very low score.
    assert not ranked or ranked[0][1] < 0.2


def test_engine_requires_fit():
    m = TfidfMatcher()
    try:
        m.query("anything")
        assert False, "expected RuntimeError"
    except RuntimeError:
        pass


def test_cosine_of_empty_vectors_is_zero():
    assert TfidfMatcher.cosine_similarity({}, {}) == 0.0


# ---------------------------------------------------------------------- #
# Chatbot end-to-end
# ---------------------------------------------------------------------- #
def _bot():
    return FAQChatbot(FAQS)


def test_bot_loads_faqs():
    bot = _bot()
    assert bot.num_faqs >= 10
    assert bot.num_indexed_phrasings > bot.num_faqs  # variations expand the index


def test_bot_answers_exact_question():
    bot = _bot()
    resp = bot.get_response("How can I track my order?")
    assert not resp.is_fallback
    assert "track" in resp.answer.lower()
    assert resp.confidence > 0.5


def test_bot_answers_paraphrase():
    bot = _bot()
    resp = bot.get_response("where is my package")
    assert not resp.is_fallback
    assert resp.category == "Orders"


def test_bot_handles_synonym_variation():
    bot = _bot()
    resp = bot.get_response("can I get my money back")
    assert not resp.is_fallback
    # "money back" is a literal variation of the returns FAQ, so it must
    # resolve there specifically (not merely to the neighboring refund FAQ).
    assert resp.faq_id == "returns"
    assert resp.category == "Returns"


def test_bot_falls_back_on_nonsense():
    bot = _bot()
    resp = bot.get_response("asdkfj zxcvb qwerty nonsense")
    assert resp.is_fallback


def test_bot_handles_empty_input():
    bot = _bot()
    resp = bot.get_response("   ")
    assert resp.is_fallback
    assert resp.confidence == 0.0


def test_response_to_dict_is_json_friendly():
    bot = _bot()
    d = bot.get_response("how do I pay").to_dict()
    assert set(d) >= {"answer", "confidence", "is_fallback", "suggestions"}
    assert isinstance(d["suggestions"], list)


def test_to_dict_suggestions_is_an_independent_copy():
    bot = _bot()
    resp = bot.get_response("how do I pay")
    d = resp.to_dict()
    d["suggestions"].append("MUTATED")
    # Mutating the serialized dict must not corrupt the live ChatResponse.
    assert "MUTATED" not in resp.suggestions


def test_top_matches_dedupes_and_ranks():
    bot = _bot()
    rows = bot.top_matches("how do I pay", k=3)
    assert 1 <= len(rows) <= 3
    for r in rows:
        assert set(r) == {"question", "category", "score"}
    questions = [r["question"] for r in rows]
    assert len(questions) == len(set(questions))            # dedup by FAQ
    scores = [r["score"] for r in rows]
    assert scores == sorted(scores, reverse=True)           # descending


def test_categories_are_unique_and_in_order():
    bot = _bot()
    cats = bot.categories()
    assert list(dict.fromkeys(cats)) == cats                # no duplicates, order kept
    assert "Orders" in cats and "Returns" in cats


def test_confident_response_populates_matched_question():
    bot = _bot()
    resp = bot.get_response("How can I track my order?")
    assert not resp.is_fallback
    assert resp.matched_question
    assert resp.faq_id == "order_track"


def test_fallback_suggestions_are_nonempty_strings():
    bot = _bot()
    resp = bot.get_response("asdkfj zxcvb qwerty nonsense")
    assert resp.is_fallback
    assert resp.suggestions
    assert all(isinstance(s, str) and s for s in resp.suggestions)


def test_accented_english_word_matches_ascii_form():
    # "café"/"naïve"-style accents should fold, not split words apart.
    from faq_chatbot.preprocess import preprocess as _pre
    assert _pre("café") == _pre("cafe")
    assert _pre("naïve") == _pre("naive")


def test_stemmer_keeps_root_s_words_consistent():
    from faq_chatbot.preprocess import preprocess as _pre
    # Root-ending-in-s singular/plural must collapse to the same stem.
    assert _pre("address")[0] == _pre("addresses")[0]
    assert _pre("status")[0] == _pre("statuses")[0]


def test_malformed_faq_missing_question_raises_valueerror(tmp_path=None):
    import json as _json
    import tempfile
    import os
    fd, path = tempfile.mkstemp(suffix=".json")
    try:
        with os.fdopen(fd, "w") as fh:
            _json.dump({"faqs": [{"id": "x", "answer": "a"}]}, fh)
        try:
            FAQChatbot(path)
            assert False, "expected ValueError for missing 'question'"
        except ValueError:
            pass
    finally:
        os.unlink(path)


# ---------------------------------------------------------------------- #
# Standalone runner (no pytest required)
# ---------------------------------------------------------------------- #
def _run_all():
    funcs = [v for k, v in sorted(globals().items())
             if k.startswith("test_") and callable(v)]
    passed = 0
    for fn in funcs:
        try:
            fn()
            print(f"  PASS  {fn.__name__}")
            passed += 1
        except Exception as exc:  # noqa: BLE001
            print(f"  FAIL  {fn.__name__}: {exc}")
    print(f"\n{passed}/{len(funcs)} tests passed.")
    return 0 if passed == len(funcs) else 1


if __name__ == "__main__":
    raise SystemExit(_run_all())
