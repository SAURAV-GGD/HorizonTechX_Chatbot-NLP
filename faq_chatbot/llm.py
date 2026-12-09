"""
Optional LLM fallback (Claude) for questions the FAQ can't answer confidently.

The core bot stays dependency-free: this only switches on when the
`anthropic` package is installed AND ANTHROPIC_API_KEY is set. Otherwise
`make_claude_responder()` returns None and the bot behaves exactly as before.

A responder is any callable `(question, context_faqs) -> str | None`, so you
can plug in another model or a fake one in tests.
"""

from __future__ import annotations

import os
from typing import Any, Callable, Dict, List, Optional

Responder = Callable[[str, List[Dict[str, Any]]], Optional[str]]

DEFAULT_MODEL = "claude-opus-5-5"

SYSTEM_PROMPT = (
    "You are {name}, a support assistant. Answer the user's question using "
    "only the FAQ entries provided. If they don't cover it, say you don't know "
    "and suggest contacting support. Reply in 1-3 short sentences, plain text, "
    "in the user's language."
)


def make_claude_responder(bot_name: str = "the FAQ assistant",
                          model: Optional[str] = None) -> Optional[Responder]:
    """Build a Claude responder, or None if no key / SDK is available."""
    if not os.environ.get("ANTHROPIC_API_KEY"):
        return None
    try:
        import anthropic
    except ImportError:
        return None

    client = anthropic.Anthropic(timeout=20.0)
    model = model or os.environ.get("ANTHROPIC_MODEL", DEFAULT_MODEL)
    system = SYSTEM_PROMPT.format(name=bot_name)

    def respond(question: str, context: List[Dict[str, Any]]) -> Optional[str]:
        faq_text = "\n\n".join(
            f"Q: {f['question']}\nA: {f['answer']}" for f in context
        )
        response = client.beta.messages.create(
            model=model,
            max_tokens=2000,
            system=system,
            output_config={"effort": "low"},
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
            messages=[{
                "role": "user",
                "content": f"FAQ entries:\n{faq_text}\n\nQuestion: {question}",
            }],
        )
        if response.stop_reason == "refusal":
            return None
        text = "".join(b.text for b in response.content if b.type == "text")
        return text.strip() or None

    return respond
