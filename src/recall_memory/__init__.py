"""recall-memory: long-term memory for a personal AI agent.

SQLite store, BM25 + MiniLM hybrid search, and auto-recall of relevant past
lines. numpy is the only dependency."""

from . import bm25, embed, rerank, store
from .memory import Hit, Memory

__version__ = "0.2.0"
__all__ = ["Hit", "Memory", "bm25", "embed", "rerank", "store", "__version__"]
