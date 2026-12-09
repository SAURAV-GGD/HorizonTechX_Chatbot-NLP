#!/usr/bin/env python3
"""
Optional web chat interface for the FAQ chatbot (Flask).

Run:
    pip install flask
    python app.py
    # then open http://127.0.0.1:5000

The core chatbot has NO dependencies; Flask is only needed for this web UI.
The browser talks to a small JSON API (`POST /api/chat`) and the bot logic
is exactly the same code the CLI uses.
"""

from __future__ import annotations

from pathlib import Path

try:
    from flask import Flask, jsonify, render_template, request
except ImportError as exc:  # pragma: no cover - friendly message if Flask missing
    raise SystemExit(
        "Flask is not installed. Run `pip install flask` to use the web UI, "
        "or use the dependency-free CLI instead: `python cli.py`."
    ) from exc

from faq_chatbot import FAQChatbot, make_claude_responder

BASE_DIR = Path(__file__).parent
FAQS_PATH = BASE_DIR / "data" / "faqs.json"

app = Flask(__name__)
# Reject oversized request bodies before parsing (cheap DoS guard).
app.config["MAX_CONTENT_LENGTH"] = 64 * 1024  # 64 KB
MAX_MESSAGE_LEN = 2000

bot = FAQChatbot(FAQS_PATH)
# Optional: Claude answers weak matches when `anthropic` + ANTHROPIC_API_KEY are set.
bot.llm = make_claude_responder(bot.meta.get("name", "FAQ Bot"))


@app.route("/")
def index():
    return render_template(
        "index.html",
        bot_name=bot.meta.get("name", "FAQ Bot"),
        num_faqs=bot.num_faqs,
        categories=bot.categories(),
    )


@app.route("/api/chat", methods=["POST"])
def chat():
    data = request.get_json(silent=True) or {}
    raw = data.get("message")

    if raw is not None and not isinstance(raw, str):
        return jsonify({"error": "message must be a string"}), 400

    message = (raw or "").strip()
    if not message:
        return jsonify({"error": "Empty message"}), 400
    if len(message) > MAX_MESSAGE_LEN:
        return jsonify({
            "error": f"Message too long (max {MAX_MESSAGE_LEN} characters)."
        }), 400

    response = bot.get_response(message)
    return jsonify(response.to_dict())


@app.route("/api/health")
def health():
    return jsonify({"status": "ok", "faqs": bot.num_faqs})


if __name__ == "__main__":
    # debug=False by default; flip to True while developing locally.
    app.run(host="127.0.0.1", port=5000, debug=False)
