"""The budget manager: assemble multi-layer context that fits a context window.

Workflow
--------
``guard()``  — cheap pre-check at the pipeline entrance; reject input that is
               hopelessly oversized before paying for a model call.
``fit()``    — given the actual content of each layer, return a trimmed copy
               guaranteed to sit under ``total_ceiling - reserve``.

Trimming happens in two passes:

1. **Per-layer cap** — each layer is truncated to its own ``max_tokens``.
2. **Global eviction** — if the assembled prompt still overflows, layers are
   reduced in *ascending priority* order (lowest first), never below their
   ``min_tokens`` floor, until the total fits.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Union

from .budget import Layer
from .counters import TokenCounter
from .exceptions import BudgetExceededError, UnknownLayerError

# A layer's content is either a single block of text, or an ordered list of
# chunks (e.g. retrieved documents) where earlier == more important.
LayerContent = Union[str, Sequence[str]]


@dataclass
class FitResult:
    """Outcome of :meth:`TokenBudgetManager.fit`.

    Attributes
    ----------
    content:
        The trimmed content per layer, same shape (str or list) as the input.
    usage:
        Token count per layer after trimming.
    total:
        Sum of ``usage`` values.
    ceiling:
        The effective ceiling used (``total_ceiling - reserve``).
    trimmed:
        Names of layers whose content was reduced from the original.
    fits:
        ``True`` if ``total <= ceiling``. Only ``False`` when ``min_tokens``
        floors collectively exceed the ceiling (a configuration problem).
    """

    content: Dict[str, LayerContent]
    usage: Dict[str, int]
    total: int
    ceiling: int
    trimmed: List[str]
    fits: bool


class TokenBudgetManager:
    """Allocate a context window across named layers, deterministically.

    Parameters
    ----------
    layers:
        The context sources, each with its own cap and priority.
    total_ceiling:
        Hard upper bound for the whole prompt — typically the model's context
        window minus the reserved space for the response.
    reserve:
        Safety margin kept free below ``total_ceiling`` (absorbs counter
        approximation error and chat-format overhead). Defaults to 0.
    counter:
        The token counter to use.
    """

    def __init__(
        self,
        layers: Sequence[Layer],
        total_ceiling: int,
        counter: TokenCounter,
        reserve: int = 0,
    ) -> None:
        if not layers:
            raise ValueError("at least one layer is required")
        names = [layer.name for layer in layers]
        if len(names) != len(set(names)):
            raise ValueError("layer names must be unique")
        if reserve < 0:
            raise ValueError("reserve must be >= 0")
        if reserve >= total_ceiling:
            raise ValueError("reserve must be smaller than total_ceiling")

        self._layers = list(layers)
        self._by_name = {layer.name: layer for layer in layers}
        self.total_ceiling = total_ceiling
        self.reserve = reserve
        self.counter = counter

    @property
    def effective_ceiling(self) -> int:
        """The token budget actually available to layer content."""
        return self.total_ceiling - self.reserve

    # -- entry guard --------------------------------------------------------

    def guard(self, text_or_tokens: Union[str, int]) -> int:
        """Reject input that cannot possibly fit, before an expensive call.

        Pass either raw text (it will be counted) or a pre-computed token
        count. Returns the token count on success; raises
        :class:`BudgetExceededError` if it exceeds ``total_ceiling``.
        """
        tokens = (
            text_or_tokens
            if isinstance(text_or_tokens, int)
            else self.counter.count(text_or_tokens)
        )
        if tokens > self.total_ceiling:
            raise BudgetExceededError(tokens, self.total_ceiling)
        return tokens

    # -- main allocation ----------------------------------------------------

    def fit(self, contents: Dict[str, LayerContent]) -> FitResult:
        """Trim ``contents`` so the assembled prompt fits the budget."""
        for name in contents:
            if name not in self._by_name:
                raise UnknownLayerError(name, list(self._by_name))

        fitted: Dict[str, LayerContent] = {}
        usage: Dict[str, int] = {}
        original_tokens: Dict[str, int] = {}

        # Pass 1 — per-layer cap. A missing layer defaults to empty text and
        # simply contributes nothing.
        for layer in self._layers:
            raw = contents.get(layer.name, "")
            original_tokens[layer.name] = self._measure(raw)
            capped, tokens = self._truncate(raw, layer.max_tokens)
            fitted[layer.name] = capped
            usage[layer.name] = tokens

        # Pass 2 — global eviction (ascending priority).
        total = sum(usage.values())
        overflow = total - self.effective_ceiling
        if overflow > 0:
            for layer in sorted(self._layers, key=lambda ly: ly.priority):
                if overflow <= 0:
                    break
                reclaimable = usage[layer.name] - layer.min_tokens
                if reclaimable <= 0:
                    continue
                reduce_by = min(overflow, reclaimable)
                new_cap = usage[layer.name] - reduce_by
                shrunk, tokens = self._truncate(fitted[layer.name], new_cap)
                overflow -= usage[layer.name] - tokens
                fitted[layer.name] = shrunk
                usage[layer.name] = tokens

        total = sum(usage.values())
        trimmed = [
            layer.name
            for layer in self._layers
            if usage[layer.name] < original_tokens[layer.name]
        ]
        return FitResult(
            content=fitted,
            usage=usage,
            total=total,
            ceiling=self.effective_ceiling,
            trimmed=trimmed,
            fits=total <= self.effective_ceiling,
        )

    # -- internals ----------------------------------------------------------

    def _measure(self, content: LayerContent) -> int:
        if isinstance(content, str):
            return self.counter.count(content)
        return sum(self.counter.count(chunk) for chunk in content)

    def _truncate(self, content: LayerContent, max_tokens: int):
        """Truncate text or an ordered chunk list to <= ``max_tokens``."""
        if isinstance(content, str):
            return self._truncate_text(content, max_tokens)
        return self._truncate_chunks(list(content), max_tokens)

    def _truncate_text(self, text: str, max_tokens: int):
        if max_tokens <= 0:
            return "", 0
        tokens = self.counter.count(text)
        if tokens <= max_tokens:
            return text, tokens
        # Binary search the longest character prefix within budget. Works for
        # any counter without needing a tokenizer-specific decode step.
        lo, hi = 0, len(text)
        best = ""
        best_tokens = 0
        while lo <= hi:
            mid = (lo + hi) // 2
            candidate = text[:mid]
            cand_tokens = self.counter.count(candidate)
            if cand_tokens <= max_tokens:
                best, best_tokens = candidate, cand_tokens
                lo = mid + 1
            else:
                hi = mid - 1
        return best, best_tokens

    def _truncate_chunks(self, chunks: List[str], max_tokens: int):
        """Keep whole chunks from the front; truncate the boundary chunk."""
        if max_tokens <= 0:
            return [], 0
        kept: List[str] = []
        used = 0
        for chunk in chunks:
            ctokens = self.counter.count(chunk)
            if used + ctokens <= max_tokens:
                kept.append(chunk)
                used += ctokens
            else:
                remaining = max_tokens - used
                if remaining > 0:
                    partial, ptokens = self._truncate_text(chunk, remaining)
                    if partial:
                        kept.append(partial)
                        used += ptokens
                break
        return kept, used
