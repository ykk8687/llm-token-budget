"""token_budget — layered token-budget management for LLM context windows.

A small, dependency-light library that keeps the prompt you send to an LLM
inside its context window *by construction*, instead of discovering the
overflow at request time.

Core ideas
----------
1. **Per-layer caps** — every context source (system prompt, history, retrieved
   docs, the user question, ...) gets its own token ceiling. No single source
   can grow without bound.
2. **Entry guard** — a hard ceiling that rejects oversized input *before* it
   reaches an expensive model call.
3. **Priority-based eviction** — when the assembled prompt still exceeds the
   global ceiling, low-priority layers are trimmed first so high-value context
   (the system prompt, the actual question) survives.
4. **Pluggable counters** — exact (tiktoken) or heuristic counting behind one
   ``TokenCounter`` protocol, so the same budget logic works across providers.

Example
-------
>>> from token_budget import TokenBudgetManager, Layer, ApproximateCounter
>>> mgr = TokenBudgetManager(
...     layers=[
...         Layer("system", max_tokens=500, priority=100),
...         Layer("question", max_tokens=500, priority=90),
...         Layer("history", max_tokens=2000, priority=50),
...         Layer("rag", max_tokens=3000, priority=40),
...     ],
...     total_ceiling=4096,
...     reserve=256,
...     counter=ApproximateCounter(),
... )
>>> result = mgr.fit({"system": "...", "question": "...", "history": [...], "rag": [...]})
>>> result.total <= 4096 - 256
True
"""

from .budget import Layer
from .counters import (
    ApproximateCounter,
    CallableCounter,
    TiktokenCounter,
    TokenCounter,
)
from .exceptions import BudgetExceededError, UnknownLayerError
from .manager import FitResult, TokenBudgetManager

__all__ = [
    "Layer",
    "TokenCounter",
    "ApproximateCounter",
    "TiktokenCounter",
    "CallableCounter",
    "TokenBudgetManager",
    "FitResult",
    "BudgetExceededError",
    "UnknownLayerError",
]

__version__ = "0.1.0"
