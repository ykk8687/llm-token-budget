"""Exceptions raised by token_budget."""

from __future__ import annotations


class TokenBudgetError(Exception):
    """Base class for all token_budget errors."""


class BudgetExceededError(TokenBudgetError):
    """Raised by the entry guard when input exceeds the hard ceiling.

    Attributes
    ----------
    tokens:
        The measured token count of the input.
    ceiling:
        The hard ceiling that was exceeded.
    """

    def __init__(self, tokens: int, ceiling: int) -> None:
        self.tokens = tokens
        self.ceiling = ceiling
        super().__init__(
            f"input is {tokens} tokens, exceeds hard ceiling of {ceiling} "
            f"(over by {tokens - ceiling})"
        )


class UnknownLayerError(TokenBudgetError):
    """Raised when ``fit()`` receives content for a layer that was not declared."""

    def __init__(self, name: str, known: list[str]) -> None:
        self.name = name
        self.known = known
        super().__init__(
            f"unknown layer {name!r}; declared layers are: {', '.join(known)}"
        )
