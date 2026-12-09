#!/usr/bin/env python3
"""
Interactive command-line chat interface for the FAQ chatbot.

Usage:
    python cli.py                 # start chatting
    python cli.py --debug         # also show match scores / top candidates
    python cli.py --faqs path.json

Type your question and press Enter. Type 'quit', 'exit', or 'bye' to leave,
or '/help' for the list of commands.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from faq_chatbot import FAQChatbot, make_claude_responder

# ANSI colors – disabled automatically when output isn't a terminal.
class _C:
    BOT = "\033[96m"     # cyan
    USER = "\033[92m"    # green
    DIM = "\033[90m"     # grey
    BOLD = "\033[1m"
    RESET = "\033[0m"


def _supports_color() -> bool:
    return sys.stdout.isatty()


def color(text: str, code: str) -> str:
    return f"{code}{text}{_C.RESET}" if _supports_color() else text


HELP_TEXT = """
Commands:
  /help            Show this help
  /categories      List the FAQ topics I can help with
  /debug           Toggle debug mode (show match scores)
  quit | exit | bye   Leave the chat
"""


def print_response(bot: FAQChatbot, user_input: str, debug: bool) -> None:
    response = bot.get_response(user_input)

    print(color("Bot: ", _C.BOT) + response.answer)

    if response.suggestions and (response.is_fallback or debug):
        print(color("     You might also ask:", _C.DIM))
        for q in response.suggestions:
            print(color(f"       • {q}", _C.DIM))

    if debug:
        meta = f"     [confidence={response.confidence:.3f}"
        if response.matched_question:
            meta += f" | matched=\"{response.matched_question}\""
        if response.category:
            meta += f" | category={response.category}"
        meta += "]"
        print(color(meta, _C.DIM))
        print(color("     top matches: " + ", ".join(
            f"{m['question']} ({m['score']})" for m in bot.top_matches(user_input)
        ), _C.DIM))
    print()


def main() -> int:
    parser = argparse.ArgumentParser(description="FAQ chatbot CLI")
    parser.add_argument(
        "--faqs",
        default=str(Path(__file__).parent / "data" / "faqs.json"),
        help="Path to the FAQ JSON knowledge base.",
    )
    parser.add_argument("--debug", action="store_true",
                        help="Show match scores and candidates.")
    parser.add_argument("--threshold", type=float, default=0.20,
                        help="Confidence threshold for a confident answer.")
    args = parser.parse_args()

    try:
        bot = FAQChatbot(args.faqs, threshold=args.threshold)
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error loading FAQs: {exc}", file=sys.stderr)
        return 1

    debug = args.debug

    name = bot.meta.get("name", "FAQ Bot")
    bot.llm = make_claude_responder(name)  # None unless anthropic + key are set
    print(color(f"\n=== {name} ===", _C.BOLD))
    print(color(f"Loaded {bot.num_faqs} FAQs "
                f"({bot.num_indexed_phrasings} phrasings) across "
                f"{len(bot.categories())} topics.", _C.DIM))
    print(color("Type your question, or '/help' for commands. "
                "Type 'quit' to exit.\n", _C.DIM))

    while True:
        try:
            user_input = input(color("You: ", _C.USER)).strip()
        except (EOFError, KeyboardInterrupt):
            print("\n" + color("Bot: ", _C.BOT) + "Goodbye! 👋")
            return 0

        if not user_input:
            continue

        lowered = user_input.lower()
        if lowered in {"quit", "exit", "bye"}:
            print(color("Bot: ", _C.BOT) + "Goodbye! Have a great day. 👋")
            return 0
        if lowered == "/help":
            print(HELP_TEXT)
            continue
        if lowered == "/categories":
            print(color("Bot: ", _C.BOT) + "I can help with: "
                  + ", ".join(bot.categories()) + "\n")
            continue
        if lowered == "/debug":
            debug = not debug
            print(color(f"[debug mode {'on' if debug else 'off'}]\n", _C.DIM))
            continue

        print_response(bot, user_input, debug)


if __name__ == "__main__":
    raise SystemExit(main())
