# token-budget

**Layered token-budget management for LLM context windows.**

Keep every prompt you send to an LLM inside its context window *by construction* —
instead of discovering the overflow when the API returns a 400, or watching a
single runaway source blow up your token bill.

Zero required dependencies. Deterministic. ~300 lines.

```python
from token_budget import TokenBudgetManager, Layer, ApproximateCounter

manager = TokenBudgetManager(
    layers=[
        Layer("system",   max_tokens=500,  priority=100),  # never sacrificed
        Layer("question", max_tokens=500,  priority=90),   # the user's actual ask
        Layer("history",  max_tokens=2000, priority=50),   # nice to have
        Layer("rag",      max_tokens=3000, priority=40),   # first to be trimmed
    ],
    total_ceiling=4096,   # model context window…
    reserve=256,          # …minus headroom for the response + format overhead
    counter=ApproximateCounter(),
)

result = manager.fit({
    "system":   system_prompt,
    "question": user_question,
    "history":  conversation_history,        # a long string
    "rag":      retrieved_chunks,            # an ordered list, most relevant first
})

assert result.total <= result.ceiling      # guaranteed
prompt = assemble(result.content)           # trimmed, fits every time
```

## Why this exists

This is a clean-room reimplementation of a mechanism I built and ran in
production for an LLM customer-service system. Two failures motivated it:

1. **A local open-source model fell into token-repetition loops** on ~16% of
   replies — a single response ballooning until something cut it off.
2. **The usable context window shrank from 16K to 4K** after a model swap, and a
   budget that summed to ~8K silently truncated the *most important* part of the
   prompt (the system instructions), because nothing enforced a global ceiling.

The lesson: **don't try to stop token blow-ups after they start — make the prompt
unable to grow too large in the first place.** That means a fixed budget per
source, a hard guard at the entrance, and an explicit priority order for what
gets dropped when space runs out. This library is that idea, extracted and
generalized with no business logic attached.

## How it works

`fit()` trims in two deterministic passes:

| Pass | What it does |
|------|--------------|
| **1. Per-layer cap** | Each layer is truncated to its own `max_tokens`. No single source can dominate the window. |
| **2. Global eviction** | If the assembled prompt still exceeds `total_ceiling - reserve`, layers are reduced in **ascending priority** order — never below their `min_tokens` floor — until it fits. High-value context (system prompt, the question) survives; low-value context (stale history, low-rank retrieval) is sacrificed first. |

Plus an **entry guard** for the cheap pre-check:

```python
from token_budget import BudgetExceededError

try:
    manager.guard(incoming_text)      # count once, reject if hopeless
except BudgetExceededError as exc:
    return f"too large: {exc.tokens} > {exc.ceiling}"
# …otherwise proceed to the expensive model call
```

### Content shapes

A layer's content is either:

- **a string** — truncated to fit (binary-search on the longest prefix, so it
  works with *any* counter, no tokenizer-specific decode needed); or
- **an ordered list of chunks** (e.g. retrieved documents, most-relevant first)
  — whole chunks are kept from the front, the boundary chunk is partially
  truncated, the rest are dropped.

### Pluggable counters

All counting goes through one `TokenCounter` protocol, so the same budget logic
works across providers:

- `ApproximateCounter(chars_per_token=4)` — no dependencies; pass `~1.5` for
  CJK-heavy text.
- `TiktokenCounter("cl100k_base")` / `TiktokenCounter.for_model("gpt-4o")` —
  exact for OpenAI, a good approximation elsewhere (optional `tiktoken` extra).
- `CallableCounter(fn)` — wrap any provider SDK's native token-count endpoint.

## Install

```bash
pip install -e .            # from a checkout
pip install -e ".[dev]"     # with pytest + tiktoken
```

## Run the tests

```bash
pytest
```

## Run the examples

```bash
python examples/basic_usage.py
python examples/entry_guard.py
```

## Design notes

- **Deterministic by design** — given the same input and counter, `fit()` always
  produces the same trim. No sampling, no model calls inside the budgeter. That
  makes it unit-testable and safe to put on the hot path.
- **Priority eviction over proportional shrink** — proportionally shrinking every
  layer degrades the parts you most need to keep. Sacrificing whole low-priority
  layers first preserves answer quality under pressure.
- **`fits=False` instead of a silent lie** — if `min_tokens` floors collectively
  exceed the ceiling (a configuration mistake), `fit()` returns its best effort
  with `fits=False` rather than pretending it succeeded.

## License

MIT
