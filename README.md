<p align="center">
  <img src="demmm.gif" width="700">
</p>
<div align="center">

# 🤖 AI Chatbot for FAQs

**A lightweight, dependency-free FAQ chatbot powered by classic NLP**

Understands natural-language questions and answers them from a knowledge base using
**text preprocessing → TF-IDF vectorization → cosine-similarity matching**.

[![Python](https://img.shields.io/badge/Python-3.8%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Dependencies](https://img.shields.io/badge/core%20dependencies-none-success)](#-installation)
[![Tests](https://img.shields.io/badge/tests-39%20passing-success)](#-testing)
[![Interface](https://img.shields.io/badge/interface-CLI%20%2B%20Web-blue)](#-usage)
[![License](https://img.shields.io/badge/license-MIT-lightgrey)](#-license)

</div>

---

## 📑 Table of Contents

- [Overview](#-overview)
- [Features](#-features)
- [How It Works](#-how-it-works)
- [Project Structure](#-project-structure)
- [Installation](#-installation)
- [Usage](#-usage)
- [Customizing the Knowledge Base](#-customizing-the-knowledge-base)
- [Configuration](#-configuration)
- [Programmatic API](#-programmatic-api)
- [Testing](#-testing)
- [Design Notes & Roadmap](#-design-notes--roadmap)
- [License](#-license)

---

## 📖 Overview

This project is a self-contained **FAQ assistant** that maps a user's free-text
question to the most relevant entry in a knowledge base and returns its answer.
It implements the full NLP pipeline by hand — preprocessing, TF-IDF
vectorization, and cosine similarity — in **pure Python with no required
third-party packages**, so it runs anywhere, including the newest Python
releases where compiled ML wheels may not yet be available.

> **Task coverage**
>
> | Requirement | Status |
> | :--- | :---: |
> | Collect and preprocess FAQ data | ✅ |
> | Apply similarity matching / intent classification | ✅ |
> | Generate chatbot-based responses | ✅ |
> | Interactive chat interface *(optional)* | ✅ CLI **+** Web |

---

## ✨ Features

- **Zero dependencies** for the core engine — runs on a clean Python install.
- **TF-IDF + cosine similarity** matching, implemented from scratch and fully documented.
- **Intent matching via phrasing variations** — add example phrasings per FAQ to boost recall.
- **Confidence threshold & graceful fallback** — never confidently answers nonsense; suggests the closest questions instead.
- **Two interfaces** — a colorized interactive **CLI** and an optional **Flask web chat UI**.
- **Robust input handling** — validates the knowledge base, folds accents, and guards the web API against malformed or oversized input.
- **Typo tolerance** — "pasword" or "warrenty" still finds the right answer (stdlib `difflib`), scored a little lower than the exact word.
- **Synonyms** — map "postage", "courier" → "shipping" in the knowledge base instead of repeating variations.
- **Small talk** — "hi", "thanks", "bye", "who are you" get a friendly reply instead of the fallback.
- **Optional AI fallback** — when no FAQ matches confidently, Claude answers from the closest FAQs (only if `anthropic` is installed and `ANTHROPIC_API_KEY` is set).
- **Tested** — 39 unit/integration tests that run with *or* without `pytest`; none touch the network.

---

## ⚙️ How It Works

```
   User text
       │
       ▼
┌──────────────┐   ┌──────────────┐   ┌────────────────────┐   ┌─────────────┐
│  Preprocess  │──▶│ TF-IDF vector │──▶│ Cosine similarity  │──▶│  Best FAQ   │
│ clean/tokenize│   │               │   │ vs. every phrasing │   │             │
└──────────────┘   └──────────────┘   └────────────────────┘   └──────┬──────┘
                                                                       │
                                              confident? ── yes ──▶ answer
                                                   │
                                                   └── no ──▶ fallback + suggestions
```

1. **Preprocess** — `faq_chatbot/preprocess.py`
   Lowercase → fold accents → strip punctuation → tokenize → remove stopwords →
   light stemming (so `orders`, `ordering`, `ordered` all collapse to `order`).

2. **Similarity matching** — `faq_chatbot/engine.py`
   Every FAQ — its canonical question **and** its alternate phrasings
   (`variations`) — becomes a TF-IDF vector. The user's message is vectorized
   the same way, and the FAQ with the highest **cosine similarity** wins. Rare,
   meaningful words (`refund`, `warranty`) outweigh common ones (`how`, `do`).

3. **Response generation** — `faq_chatbot/chatbot.py`
   If the best match clears the confidence **threshold**, its answer is
   returned. Otherwise the bot falls back politely and offers the closest
   matching questions as suggestions.

---

## 📂 Project Structure

```
chatbot/
├── data/
│   └── faqs.json             # Knowledge base — edit this to add your own FAQs
├── faq_chatbot/              # Reusable, dependency-free bot package
│   ├── __init__.py           # Public API: FAQChatbot, TfidfMatcher, preprocess
│   ├── preprocess.py         # Text cleaning, tokenizing, accent folding, stemming
│   ├── engine.py             # TF-IDF + cosine-similarity matcher
│   └── chatbot.py            # FAQChatbot: loads FAQs, returns structured responses
├── templates/
│   └── index.html            # Web chat UI (served by Flask)
├── tests/
│   └── test_chatbot.py       # Test suite (runs with or without pytest)
├── cli.py                    # Interactive command-line chat
├── app.py                    # Optional Flask web server
├── requirements.txt          # Optional extras only (Flask, pytest)
└── README.md
```

---

## 🚀 Installation

The **core chatbot and CLI need no installation** — just Python 3.8 or newer.

```bash
# Clone or download the project, then:
cd chatbot
python cli.py          # that's it — start chatting
```

Optional extras (web UI and the pytest runner):

```bash
pip install -r requirements.txt
```

---

## 💬 Usage

### Command-line interface

```bash
python cli.py                 # start chatting
python cli.py --debug         # also show match scores and top candidates
python cli.py --threshold 0.3 # require higher confidence before answering
```

**Example session**

```text
=== TechNova Support FAQ Bot ===
Loaded 12 FAQs (55 phrasings) across 7 topics.

You: where is my package
Bot: You can track your order by logging into your account and visiting the
     'My Orders' page. Each order shows a live tracking link once it has shipped.

You: can I get my money back
Bot: We accept returns within 30 days of delivery for unused items in their
     original packaging...
```

In-chat commands: `/help`, `/categories`, `/debug`, and `quit` to exit.

### Web interface

```bash
pip install flask
python app.py
# open http://127.0.0.1:5000 in your browser
```

A clean chat UI with topic shortcuts, confidence indicators, and clickable
"did you mean" suggestions. The browser talks to a small JSON API
(`POST /api/chat`) backed by the exact same engine the CLI uses.

---

## 🛠 Customizing the Knowledge Base

Open `data/faqs.json` and add entries — no retraining needed; the index rebuilds
automatically on startup.

```json
{
  "id": "shipping_time",
  "category": "Shipping",
  "question": "How long does shipping take?",
  "variations": [
    "delivery time",
    "when will my order arrive"
  ],
  "answer": "Standard shipping takes 3-5 business days..."
}
```

| Field | Required | Purpose |
| :--- | :---: | :--- |
| `question` | ✅ | The canonical question. |
| `answer` | ✅ | The reply the bot returns. |
| `variations` | — | Alternate phrasings users might type. **More variations → better matching.** This is the simple "intent classification" knob. |
| `category` | — | Topic label, shown in suggestions and `/categories`. |
| `id` | — | Stable identifier, useful for debugging and integrations. |

Two optional top-level sections sit next to `faqs`:

```json
"synonyms": {
  "shipping": ["postage", "courier", "delivery charge"]
},
"smalltalk": [
  { "patterns": ["hi", "hello"], "answer": "Hello! How can I help?" }
]
```

- **`synonyms`** — each phrase is rewritten to its canonical word (whole words, case-insensitive) in both the FAQs and the user's message before matching.
- **`smalltalk`** — answered only when the *whole* message is one of the patterns, so "hi, how do I reset my password?" still gets the FAQ answer.

### Optional AI fallback

```bash
pip install anthropic
export ANTHROPIC_API_KEY=...        # ANTHROPIC_MODEL overrides the default claude-opus-5-5
python app.py
```

When the best FAQ match is below `threshold`, the question and the 3 closest FAQs go to Claude, which answers from them (or says it doesn't know). Responses carry `"source": "faq" | "smalltalk" | "llm" | "fallback"`. Any API error falls back to the normal "not sure" reply. You can plug in any other model with `FAQChatbot(path, llm=my_fn)` where `my_fn(question, faqs) -> str | None`.

---

## 🎛 Configuration

| Setting | Default | Effect |
| :--- | :---: | :--- |
| `threshold` | `0.20` | Minimum cosine similarity to answer confidently. **Higher** → more cautious (more fallbacks); **lower** → more eager. |
| `suggestion_threshold` | `0.05` | Minimum similarity for a question to be offered as a suggestion. |
| `TfidfMatcher(fuzzy_cutoff=)` | `0.8` | How close (0-1) a misspelled word must be to a known one to be corrected. Words under 4 letters are never corrected. `None` turns typo tolerance off. |
| `llm` | `None` | Optional responder for weak matches (see *Optional AI fallback*). |

```python
bot = FAQChatbot("data/faqs.json", threshold=0.20)
```

The CLI also accepts `--threshold` on the command line.

---

## 🧩 Programmatic API

Use the bot directly from your own Python code:

```python
from faq_chatbot import FAQChatbot

bot = FAQChatbot("data/faqs.json")

response = bot.get_response("how do I reset my password")

print(response.answer)            # → "Click 'Forgot Password' on the login page..."
print(response.confidence)        # → 0.87
print(response.matched_question)  # → "How do I reset my password?"
print(response.category)          # → "Account"
print(response.is_fallback)       # → False
print(response.to_dict())         # → JSON-serializable dict (used by the web API)
```

---

## ✅ Testing

```bash
# No dependencies required:
python tests/test_chatbot.py

# Or with pytest:
pip install pytest
pytest -q
```

The suite (**39 tests**) covers preprocessing, the TF-IDF engine, end-to-end
chatbot responses, fallback behavior, accent folding, stemming edge cases, and
knowledge-base validation.

---

## 🧠 Design Notes & Roadmap

**Why hand-rolled TF-IDF instead of scikit-learn?**
It keeps the project dependency-free and transparent — every step is readable
and explainable, which is the whole point of the exercise. For a knowledge base
of dozens (or hundreds) of FAQs it is more than fast enough.

**Language scope.**
The tokenizer is English/ASCII-focused. Accents are folded (`café` → `cafe`),
but non-Latin scripts (e.g. Cyrillic, CJK) produce no tokens and gracefully
route to the fallback response.

**Possible extensions**
- Swap the matcher for **sentence embeddings** (`sentence-transformers`) for
  deeper semantic understanding of paraphrases.
- Add a trained **intent classifier** (logistic regression or a small neural
  net) on top of the `variations`.
- Persist conversation history or add multi-turn context.

---

## 📜 License

Released under the **MIT License** — free to use, modify, and distribute.

<div align="center">

*Built as an NLP internship project · Powered by classic information-retrieval techniques.*

</div>
