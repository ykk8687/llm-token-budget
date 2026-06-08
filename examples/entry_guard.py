"""Use the entry guard to reject hopeless input before paying for a model call.

Run: python examples/entry_guard.py
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from token_budget import ApproximateCounter, BudgetExceededError, Layer, TokenBudgetManager

manager = TokenBudgetManager(
    layers=[Layer("input", max_tokens=1000, priority=0)],
    total_ceiling=1000,
    counter=ApproximateCounter(),
)


def handle(user_input: str) -> str:
    try:
        tokens = manager.guard(user_input)
    except BudgetExceededError as exc:
        # Fail fast and cheaply — no model call, no half-truncated prompt.
        return f"rejected: input too large ({exc.tokens} > {exc.ceiling} tokens)"
    return f"accepted: {tokens} tokens, proceeding to the model"


print(handle("a normal message"))
print(handle("x" * 8000))  # ~2000 tokens, over the 1000 ceiling
