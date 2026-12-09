"""
FAQChatbot: ties preprocessing + the TF-IDF engine into a usable bot.

Design notes
------------
* Each FAQ has a canonical `question` plus optional `variations` (different
  ways a user might phrase the same thing). We index EVERY phrasing as its
  own searchable document, all pointing back to the same FAQ. This is a
  simple but effective form of intent matching: the more example phrasings
  you add, the better recall gets.
* `get_response()` returns a structured result (not just a string) so the
  CLI, the web app, and the tests can all share the same logic.
* A confidence threshold guards against confidently answering nonsense. If
  the best match is too weak, we fall back to a polite "I'm not sure" plus
  the closest-matching questions as suggestions.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from .engine import TfidfMatcher
from .llm import Responder
from .preprocess import apply_synonyms, preprocess, tokenize


@dataclass
class ChatResponse:
    """Structured chatbot reply."""
    answer: str
    confidence: float
    matched_question: Optional[str] = None
    category: Optional[str] = None
    faq_id: Optional[str] = None
    is_fallback: bool = False
    suggestions: List[str] = field(default_factory=list)
    # Who answered: "faq", "smalltalk", "llm" or "fallback".
    source: str = "faq"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "answer": self.answer,
            "confidence": round(self.confidence, 4),
            "matched_question": self.matched_question,
            "category": self.category,
            "faq_id": self.faq_id,
            "is_fallback": self.is_fallback,
            "source": self.source,
            # Copy so the serialized dict is an independent snapshot, not an
            # alias of the live ChatResponse.suggestions list.
            "suggestions": list(self.suggestions),
        }


# Internal record linking one searchable phrasing back to its FAQ.
@dataclass
class _Entry:
    text: str          # the phrasing we index (question or a variation)
    faq_index: int     # position of the owning FAQ in self.faqs


class FAQChatbot:
    DEFAULT_FALLBACK = (
        "I'm sorry, I'm not sure I understood that. Could you rephrase your "
        "question? You can ask me about orders, shipping, returns, payments, "
        "your account, or contacting support."
    )

    def __init__(self, faqs_path: str | Path,
                 threshold: float = 0.20,
                 suggestion_threshold: float = 0.05,
                 llm: Optional[Responder] = None) -> None:
        """
        Args:
            faqs_path: path to the FAQ JSON knowledge base.
            threshold: minimum cosine similarity to treat a match as a
                confident answer. Below this we fall back.
            suggestion_threshold: minimum similarity for an entry to be worth
                offering as a "did you mean..." suggestion.
            llm: optional `(question, context_faqs) -> str | None` asked when
                no FAQ matches confidently (see faq_chatbot.llm). If it fails
                or returns nothing, the normal fallback is used.
        """
        self.faqs_path = Path(faqs_path)
        self.threshold = threshold
        self.suggestion_threshold = suggestion_threshold
        self.llm = llm

        self.meta: Dict[str, Any] = {}
        self.faqs: List[Dict[str, Any]] = []
        self.synonyms: Dict[str, List[str]] = {}
        self._smalltalk: Dict[str, str] = {}   # normalized phrase -> answer
        self._entries: List[_Entry] = []
        self.matcher = TfidfMatcher()

        self._load()
        self._build_index()

    # ------------------------------------------------------------------ #
    # Setup
    # ------------------------------------------------------------------ #
    def _load(self) -> None:
        if not self.faqs_path.exists():
            raise FileNotFoundError(f"FAQ file not found: {self.faqs_path}")
        with self.faqs_path.open(encoding="utf-8") as fh:
            try:
                data = json.load(fh)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON in FAQ file {self.faqs_path}: {exc}"
                ) from exc

        if not isinstance(data, dict):
            raise ValueError(
                f"FAQ file {self.faqs_path} must contain a JSON object at the "
                f"top level (got {type(data).__name__})."
            )

        self.meta = data.get("meta", {})
        self.faqs = data.get("faqs", [])
        if not isinstance(self.faqs, list):
            raise ValueError(f"'faqs' in {self.faqs_path} must be a list.")
        if not self.faqs:
            raise ValueError("FAQ knowledge base is empty.")

        # Optional sections; a knowledge base without them works as before.
        self.synonyms = data.get("synonyms", {})
        if not isinstance(self.synonyms, dict):
            raise ValueError(f"'synonyms' in {self.faqs_path} must be an object.")
        smalltalk = data.get("smalltalk", [])
        if not isinstance(smalltalk, list):
            raise ValueError(f"'smalltalk' in {self.faqs_path} must be a list.")
        self._smalltalk = {}
        for item in smalltalk:
            for phrase in item.get("patterns", []):
                self._smalltalk[self._phrase_key(phrase)] = item["answer"]

    def _build_index(self) -> None:
        """Expand every FAQ into one searchable entry per phrasing, then fit."""
        self._entries = []
        for faq_index, faq in enumerate(self.faqs):
            label = faq.get("id", f"#{faq_index}") if isinstance(faq, dict) else f"#{faq_index}"
            if not isinstance(faq, dict):
                raise ValueError(f"FAQ entry {label} must be a JSON object.")
            if not faq.get("question"):
                raise ValueError(
                    f"FAQ entry {label!r} is missing required field 'question'."
                )
            if not faq.get("answer"):
                raise ValueError(
                    f"FAQ entry {label!r} is missing required field 'answer'."
                )
            variations = faq.get("variations", [])
            if not isinstance(variations, list):
                raise ValueError(
                    f"FAQ entry {label!r}: 'variations' must be a list, "
                    f"got {type(variations).__name__}."
                )
            phrasings = [faq["question"], *variations]
            for text in phrasings:
                self._entries.append(_Entry(text=text, faq_index=faq_index))

        documents = [entry.text for entry in self._entries]
        if self.synonyms:
            # Same rewrite for FAQ phrasings and queries, so both sides agree.
            self.matcher.tokenizer = lambda text: preprocess(
                apply_synonyms(text, self.synonyms))
        self.matcher.fit(documents)

    @staticmethod
    def _phrase_key(text: str) -> str:
        """'Thank you!!' -> 'thank you': how small-talk phrases are compared."""
        return " ".join(tokenize(text))

    # ------------------------------------------------------------------ #
    # Querying
    # ------------------------------------------------------------------ #
    def get_response(self, user_input: str) -> ChatResponse:
        """Return a ChatResponse for the user's message."""
        if not user_input or not user_input.strip():
            return ChatResponse(
                answer="Please type a question and I'll do my best to help!",
                confidence=0.0,
                is_fallback=True,
                source="fallback",
            )

        # Small talk only when the WHOLE message is a known phrase, so
        # "hi, how do I reset my password?" still gets the FAQ answer.
        chit = self._smalltalk.get(self._phrase_key(user_input))
        if chit:
            return ChatResponse(answer=chit, confidence=1.0, source="smalltalk")

        ranked = self.matcher.query(user_input, top_k=len(self._entries))
        if not ranked:
            return self._fallback(user_input, ranked, 0.0,
                                  self._default_suggestions())

        best_entry_idx, best_score = ranked[0]
        best_faq = self.faqs[self._entries[best_entry_idx].faq_index]

        if best_score < self.threshold:
            # Deliberate asymmetry vs. the confident branch below: on a fallback
            # we did NOT answer, so the closest (below-threshold) match is the
            # single most useful "did you mean" suggestion and is kept, rather
            # than excluded the way the answered FAQ is on the confident path.
            return self._fallback(user_input, ranked, best_score,
                                  self._collect_suggestions(ranked))

        return ChatResponse(
            answer=best_faq["answer"],
            confidence=best_score,
            matched_question=best_faq["question"],
            category=best_faq.get("category"),
            faq_id=best_faq.get("id"),
            is_fallback=False,
            suggestions=self._collect_suggestions(ranked, exclude_faq_index=
                                                  self._entries[best_entry_idx].faq_index),
        )

    def _fallback(self, user_input: str, ranked, confidence: float,
                  suggestions: List[str]) -> ChatResponse:
        """No confident FAQ match: ask the LLM if one is set, else say so."""
        if self.llm is not None:
            context = self._context_faqs(ranked)
            try:
                answer = self.llm(user_input, context)
            except Exception:  # noqa: BLE001 - any LLM problem = plain fallback
                answer = None
            if answer:
                return ChatResponse(answer=answer, confidence=confidence,
                                    source="llm", suggestions=suggestions)
        return ChatResponse(answer=self.DEFAULT_FALLBACK, confidence=confidence,
                            is_fallback=True, suggestions=suggestions,
                            source="fallback")

    def _context_faqs(self, ranked, limit: int = 3) -> List[Dict[str, Any]]:
        """The closest FAQs (or the first few) to ground the LLM's answer."""
        picked: List[int] = []
        for entry_idx, _score in ranked:
            faq_index = self._entries[entry_idx].faq_index
            if faq_index not in picked:
                picked.append(faq_index)
            if len(picked) >= limit:
                break
        if not picked:
            picked = list(range(min(limit, len(self.faqs))))
        return [{"question": self.faqs[i]["question"],
                 "answer": self.faqs[i]["answer"]} for i in picked]

    def top_matches(self, user_input: str, k: int = 3) -> List[Dict[str, Any]]:
        """Debug helper: show the top-k FAQ matches with their scores."""
        ranked = self.matcher.query(user_input, top_k=len(self._entries))
        out: List[Dict[str, Any]] = []
        seen: set[int] = set()
        for entry_idx, score in ranked:
            faq_index = self._entries[entry_idx].faq_index
            if faq_index in seen:
                continue
            seen.add(faq_index)
            faq = self.faqs[faq_index]
            out.append({
                "question": faq["question"],
                "category": faq.get("category"),
                "score": round(score, 4),
            })
            if len(out) >= k:
                break
        return out

    # ------------------------------------------------------------------ #
    # Suggestions
    # ------------------------------------------------------------------ #
    def _collect_suggestions(self, ranked, exclude_faq_index: Optional[int] = None,
                             limit: int = 3) -> List[str]:
        """Pick a few distinct, reasonably-similar FAQ questions to suggest."""
        suggestions: List[str] = []
        seen: set[int] = set()
        if exclude_faq_index is not None:
            seen.add(exclude_faq_index)

        for entry_idx, score in ranked:
            if score < self.suggestion_threshold:
                break
            faq_index = self._entries[entry_idx].faq_index
            if faq_index in seen:
                continue
            seen.add(faq_index)
            suggestions.append(self.faqs[faq_index]["question"])
            if len(suggestions) >= limit:
                break
        return suggestions

    def _default_suggestions(self, limit: int = 3) -> List[str]:
        return [faq["question"] for faq in self.faqs[:limit]]

    # ------------------------------------------------------------------ #
    # Introspection
    # ------------------------------------------------------------------ #
    @property
    def num_faqs(self) -> int:
        return len(self.faqs)

    @property
    def num_indexed_phrasings(self) -> int:
        return len(self._entries)

    def categories(self) -> List[str]:
        seen: List[str] = []
        for faq in self.faqs:
            cat = faq.get("category")
            if cat and cat not in seen:
                seen.append(cat)
        return seen
