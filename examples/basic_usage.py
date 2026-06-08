"""Assemble a prompt that always fits a small context window.

Run: python examples/basic_usage.py
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from token_budget import ApproximateCounter, Layer, TokenBudgetManager

# A deliberately tiny window so the trimming is visible.
manager = TokenBudgetManager(
    layers=[
        Layer("system", max_tokens=80, priority=100),    # never sacrifice
        Layer("question", max_tokens=80, priority=90),    # the user's actual ask
        Layer("history", max_tokens=200, priority=50),    # nice to have
        Layer("rag", max_tokens=400, priority=40),        # first to go
    ],
    total_ceiling=400,
    reserve=40,
    counter=ApproximateCounter(),
)

system = "You are a helpful assistant. Be concise and accurate."
question = "How do I reset my password and enable two-factor authentication?"
history = "Earlier conversation turns... " * 30          # intentionally long
rag = ["Doc chunk about password reset. " * 10,
       "Doc chunk about 2FA setup. " * 10,
       "Low-relevance filler chunk. " * 10]

result = manager.fit(
    {"system": system, "question": question, "history": history, "rag": rag}
)

print(f"effective ceiling : {result.ceiling} tokens")
print(f"assembled total   : {result.total} tokens  (fits={result.fits})")
print(f"trimmed layers    : {result.trimmed}")
print("per-layer usage   :")
for name, tokens in result.usage.items():
    print(f"  {name:<10} {tokens:>4} tokens")
