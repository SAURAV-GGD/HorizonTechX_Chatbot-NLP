"""
faq_chatbot
===========
A lightweight, dependency-free FAQ chatbot built on TF-IDF + cosine similarity.

Public API:
    from faq_chatbot import FAQChatbot
"""

from .chatbot import FAQChatbot
from .engine import TfidfMatcher
from .llm import make_claude_responder
from .preprocess import apply_synonyms, preprocess, tokenize

__all__ = ["FAQChatbot", "TfidfMatcher", "apply_synonyms",
           "make_claude_responder", "preprocess", "tokenize"]
__version__ = "1.1.0"
