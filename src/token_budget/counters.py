"""Token counting strategies behind a single ``TokenCounter`` protocol.

The budget logic never counts tokens itself — it always delegates to a
``TokenCounter``. That keeps the same allocation/eviction code working whether
you count with an exact BPE tokenizer or a cheap character heuristic.
"""

from __future__ import annotations

from typing import Callable, Protocol, runtime_checkable


@runtime_checkable
class TokenCounter(Protocol):
    """Anything that can estimate the token length of a string."""

    def count(self, text: str) -> int:  # pragma: no cover - protocol
        ...


class ApproximateCounter:
    """Heuristic counter: ``len(text) / chars_per_token``.

    No dependencies, deterministic, and good enough for budgeting where a
    small over-estimate just means a slightly more conservative trim.

    ``chars_per_token`` defaults to 4 (a common rule of thumb for English).
    For CJK-heavy text a value closer to 1.5–2 is more accurate; pass your own.
    """

    def __init__(self, chars_per_token: float = 4.0) -> None:
        if chars_per_token <= 0:
            raise ValueError("chars_per_token must be positive")
        self.chars_per_token = chars_per_token

    def count(self, text: str) -> int:
        if not text:
            return 0
        return max(1, round(len(text) / self.chars_per_token))


class TiktokenCounter:
    """Exact counter backed by OpenAI's ``tiktoken`` BPE encodings.

    Exact for OpenAI models, and a solid approximation for others. ``tiktoken``
    is an optional dependency; importing this class without it raises a clear
    error rather than failing deep inside a budget computation.
    """

    def __init__(self, encoding_name: str = "cl100k_base") -> None:
        try:
            import tiktoken
        except ImportError as exc:  # pragma: no cover - depends on env
            raise ImportError(
                "TiktokenCounter requires the optional 'tiktoken' package: "
                "pip install token-budget[tiktoken]"
            ) from exc
        self._encoding = tiktoken.get_encoding(encoding_name)

    @classmethod
    def for_model(cls, model_name: str) -> "TiktokenCounter":
        """Build a counter using the encoding registered for ``model_name``."""
        import tiktoken

        encoding = tiktoken.encoding_for_model(model_name)
        return cls(encoding.name)

    def count(self, text: str) -> int:
        if not text:
            return 0
        return len(self._encoding.encode(text))


class CallableCounter:
    """Adapt any ``callable(str) -> int`` into a ``TokenCounter``.

    Useful for wrapping a provider SDK's native token-counting endpoint, e.g.::

        CallableCounter(lambda t: client.count_tokens(t).total_tokens)
    """

    def __init__(self, fn: Callable[[str], int]) -> None:
        self._fn = fn

    def count(self, text: str) -> int:
        if not text:
            return 0
        return int(self._fn(text))
