"""Declarative description of a single context layer."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Layer:
    """One named source of prompt context with its own budget.

    Parameters
    ----------
    name:
        Stable identifier; the key you pass content under in ``fit()``.
    max_tokens:
        Per-layer ceiling. The layer is truncated to at most this many tokens
        *before* the global ceiling is considered.
    priority:
        Higher survives longer. When the assembled prompt still exceeds the
        global ceiling, layers are evicted in ascending priority order, so a
        high-priority layer (system prompt, the user's question) is trimmed
        only after every lower-priority layer has been reduced to nothing.
    min_tokens:
        A floor the global eviction step will not trim below (it may still be
        capped by ``max_tokens``). Use it to guarantee, say, the last turn of
        history always survives. Defaults to 0.
    """

    name: str
    max_tokens: int
    priority: int = 0
    min_tokens: int = 0

    def __post_init__(self) -> None:
        if self.max_tokens < 0:
            raise ValueError(f"layer {self.name!r}: max_tokens must be >= 0")
        if self.min_tokens < 0:
            raise ValueError(f"layer {self.name!r}: min_tokens must be >= 0")
        if self.min_tokens > self.max_tokens:
            raise ValueError(
                f"layer {self.name!r}: min_tokens ({self.min_tokens}) "
                f"cannot exceed max_tokens ({self.max_tokens})"
            )
