"""
faq_chatbot
===========
A lightweight, dependency-free FAQ chatbot built on TF-IDF + cosine similarity.

Public API:
    from faq_chatbot import FAQChatbot
"""

from .chatbot import FAQChatbot
from .engine import TfidfMatcher
from .preprocess import preprocess, tokenize

__all__ = ["FAQChatbot", "TfidfMatcher", "preprocess", "tokenize"]
__version__ = "1.0.0"
