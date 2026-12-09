"""
Tests for typo tolerance, small talk, synonyms and the optional LLM fallback.

Run with pytest or standalone: `python tests/test_enhancements.py`.
No network: the LLM is always a fake callable here.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from faq_chatbot import FAQChatbot, TfidfMatcher  # noqa: E402
from faq_chatbot.preprocess import apply_synonyms  # noqa: E402

FAQS = ROOT / "data" / "faqs.json"


def _bot(**kw) -> FAQChatbot:
    return FAQChatbot(FAQS, **kw)


# ---------------------------------------------------------------------- #
# Typo tolerance
# ---------------------------------------------------------------------- #
def test_single_misspelled_word_still_matches():
    bot = _bot()
    assert bot.get_response("pasword").faq_id == "reset_password"
    assert bot.get_response("shiping").faq_id in {"shipping_time", "shipping_cost"}
    assert bot.get_response("warrenty").faq_id == "warranty"


def test_typo_match_scores_below_exact_match():
    bot = _bot()
    exact = bot.get_response("password").confidence
    typo = bot.get_response("pasword").confidence
    assert 0 < typo < exact


def test_fuzzy_can_be_turned_off():
    m = TfidfMatcher(fuzzy_cutoff=None).fit(["reset password"])
    assert m.query("pasword") == []


def test_short_words_are_not_fuzzed():
    # 3-letter noise must not snap to a real word ("ordr" is 4 and may).
    m = TfidfMatcher().fit(["track order"])
    assert m.query("ord") == []


def test_gibberish_still_falls_back():
    resp = _bot().get_response("asdkfj zxcvb qwerty nonsense")
    assert resp.is_fallback


# ---------------------------------------------------------------------- #
# Small talk
# ---------------------------------------------------------------------- #
def test_greeting_gets_a_reply_not_a_fallback():
    resp = _bot().get_response("Hi!")
    assert not resp.is_fallback
    assert resp.source == "smalltalk"
    assert resp.answer


def test_thanks_and_bye_are_recognised():
    bot = _bot()
    for msg in ("thanks", "Thank you so much", "bye", "who are you?"):
        assert bot.get_response(msg).source == "smalltalk", msg


def test_greeting_inside_a_real_question_answers_the_question():
    resp = _bot().get_response("hi, how do I reset my password?")
    assert resp.faq_id == "reset_password"
    assert resp.source == "faq"


# ---------------------------------------------------------------------- #
# Synonyms
# ---------------------------------------------------------------------- #
def test_apply_synonyms_replaces_whole_words_and_phrases():
    syn = {"shipping": ["postage", "delivery charge"]}
    assert apply_synonyms("Postage fees?", syn) == "shipping fees?"
    assert apply_synonyms("what is the delivery charge", syn) == "what is the shipping"
    # whole words only
    assert apply_synonyms("postages", syn) == "postages"


def test_synonym_word_matches_faq():
    resp = _bot().get_response("postage")
    assert resp.faq_id in {"shipping_time", "shipping_cost"}


# ---------------------------------------------------------------------- #
# Optional LLM fallback
# ---------------------------------------------------------------------- #
def test_llm_answers_when_faq_match_is_weak():
    seen = {}

    def fake_llm(question, context):
        seen["q"], seen["ctx"] = question, context
        return "LLM says hello"

    resp = _bot(llm=fake_llm).get_response("asdkfj zxcvb qwerty nonsense")
    assert resp.answer == "LLM says hello"
    assert resp.source == "llm"
    assert not resp.is_fallback
    assert seen["q"] == "asdkfj zxcvb qwerty nonsense"
    assert seen["ctx"] and all("question" in f and "answer" in f for f in seen["ctx"])


def test_llm_not_called_for_confident_faq_match():
    def boom(question, context):
        raise AssertionError("LLM should not be called")

    resp = _bot(llm=boom).get_response("How can I track my order?")
    assert resp.source == "faq"


def test_llm_failure_falls_back_quietly():
    def broken(question, context):
        raise RuntimeError("network down")

    resp = _bot(llm=broken).get_response("asdkfj zxcvb qwerty nonsense")
    assert resp.is_fallback and resp.source == "fallback"

    resp = _bot(llm=lambda q, c: None).get_response("asdkfj zxcvb qwerty nonsense")
    assert resp.is_fallback


def test_claude_responder_is_off_without_key():
    from faq_chatbot.llm import make_claude_responder
    old = os.environ.pop("ANTHROPIC_API_KEY", None)
    try:
        assert make_claude_responder() is None
    finally:
        if old is not None:
            os.environ["ANTHROPIC_API_KEY"] = old


def test_to_dict_includes_source():
    assert _bot().get_response("hi").to_dict()["source"] == "smalltalk"


def test_kb_without_new_sections_still_loads():
    fd, path = tempfile.mkstemp(suffix=".json")
    try:
        with os.fdopen(fd, "w") as fh:
            json.dump({"faqs": [{"question": "q one", "answer": "a"}]}, fh)
        bot = FAQChatbot(path)
        assert bot.get_response("hello").is_fallback
    finally:
        os.unlink(path)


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
            print(f"  FAIL  {fn.__name__}: {exc!r}")
    print(f"\n{passed}/{len(funcs)} tests passed.")
    return 0 if passed == len(funcs) else 1


if __name__ == "__main__":
    raise SystemExit(_run_all())
