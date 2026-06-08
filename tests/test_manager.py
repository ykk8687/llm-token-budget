import pytest

from token_budget import (
    ApproximateCounter,
    BudgetExceededError,
    Layer,
    TokenBudgetManager,
    UnknownLayerError,
)

# 1 token == 1 char keeps the arithmetic in these tests trivial to verify.
ONE_CHAR_PER_TOKEN = ApproximateCounter(chars_per_token=1)


def make_manager(total_ceiling=100, reserve=0, layers=None):
    layers = layers or [
        Layer("system", max_tokens=20, priority=100),
        Layer("question", max_tokens=20, priority=90),
        Layer("history", max_tokens=40, priority=50),
        Layer("rag", max_tokens=60, priority=40),
    ]
    return TokenBudgetManager(
        layers=layers,
        total_ceiling=total_ceiling,
        reserve=reserve,
        counter=ONE_CHAR_PER_TOKEN,
    )


# -- construction -----------------------------------------------------------


def test_rejects_empty_layers():
    with pytest.raises(ValueError):
        TokenBudgetManager([], total_ceiling=100, counter=ONE_CHAR_PER_TOKEN)


def test_rejects_duplicate_layer_names():
    with pytest.raises(ValueError):
        TokenBudgetManager(
            [Layer("a", 10), Layer("a", 10)],
            total_ceiling=100,
            counter=ONE_CHAR_PER_TOKEN,
        )


def test_rejects_reserve_larger_than_ceiling():
    with pytest.raises(ValueError):
        TokenBudgetManager(
            [Layer("a", 10)],
            total_ceiling=100,
            reserve=100,
            counter=ONE_CHAR_PER_TOKEN,
        )


# -- entry guard ------------------------------------------------------------


def test_guard_passes_within_ceiling():
    mgr = make_manager(total_ceiling=100)
    assert mgr.guard("x" * 100) == 100
    assert mgr.guard(50) == 50


def test_guard_rejects_oversized_input():
    mgr = make_manager(total_ceiling=100)
    with pytest.raises(BudgetExceededError) as exc:
        mgr.guard("x" * 101)
    assert exc.value.tokens == 101
    assert exc.value.ceiling == 100


# -- per-layer cap (pass 1) -------------------------------------------------


def test_content_within_caps_is_untouched():
    mgr = make_manager()
    result = mgr.fit(
        {"system": "a" * 10, "question": "b" * 10, "history": "c" * 10, "rag": "d" * 10}
    )
    assert result.usage == {"system": 10, "question": 10, "history": 10, "rag": 10}
    assert result.total == 40
    assert result.trimmed == []
    assert result.fits


def test_layer_truncated_to_its_own_cap():
    mgr = make_manager()
    result = mgr.fit({"system": "a" * 50})  # cap is 20
    assert result.usage["system"] == 20
    assert result.content["system"] == "a" * 20
    assert "system" in result.trimmed


def test_missing_layer_contributes_nothing():
    mgr = make_manager()
    result = mgr.fit({"question": "b" * 5})
    assert result.usage["system"] == 0
    assert result.usage["history"] == 0
    assert result.total == 5


def test_unknown_layer_raises():
    mgr = make_manager()
    with pytest.raises(UnknownLayerError):
        mgr.fit({"nonexistent": "x"})


# -- global eviction (pass 2) ----------------------------------------------


def test_eviction_trims_lowest_priority_first():
    # ceiling 50; fill every layer to its cap (20+20+40+60 = 140 -> over).
    mgr = make_manager(total_ceiling=50)
    result = mgr.fit(
        {"system": "a" * 20, "question": "b" * 20, "history": "c" * 40, "rag": "d" * 60}
    )
    assert result.total == 50
    assert result.fits
    # rag (priority 40, lowest) is sacrificed entirely first; history (50) is
    # then trimmed only by as much as still needed (down to 10, not to 0); the
    # two high-priority layers stay intact.
    assert result.usage["rag"] == 0
    assert result.usage["history"] == 10
    assert result.usage["system"] == 20
    assert result.usage["question"] == 20


def test_eviction_partially_trims_the_boundary_layer():
    mgr = make_manager(total_ceiling=70)
    result = mgr.fit(
        {"system": "a" * 20, "question": "b" * 20, "history": "c" * 40, "rag": "d" * 60}
    )
    # available 70; system+question = 40 protected, leaving 30 for history+rag.
    # rag (lowest) drops to 0, history keeps 30 of its 40.
    assert result.total == 70
    assert result.usage["rag"] == 0
    assert result.usage["history"] == 30
    assert result.usage["system"] == 20
    assert result.usage["question"] == 20


def test_min_tokens_floor_is_the_real_protection():
    # min_tokens — not priority — is the hard floor. Priority only orders the
    # trimming; a high-priority layer with no floor can still be trimmed as a
    # last resort once every lower layer is exhausted.
    layers = [
        Layer("system", max_tokens=20, priority=100, min_tokens=20),  # protected
        Layer("history", max_tokens=40, priority=10, min_tokens=15),
    ]
    mgr = make_manager(total_ceiling=25, layers=layers)
    result = mgr.fit({"system": "a" * 20, "history": "c" * 40})
    # floors sum to 35 > 25, so it genuinely cannot fit; neither floor is
    # violated and the shortfall is surfaced honestly via fits=False.
    assert result.usage["history"] == 15
    assert result.usage["system"] == 20
    assert result.total == 35
    assert not result.fits


def test_high_priority_layer_trimmed_only_as_last_resort():
    # system has no min_tokens floor, so once history is exhausted it is
    # trimmed to make the prompt fit rather than overflowing the window.
    layers = [
        Layer("system", max_tokens=20, priority=100),
        Layer("history", max_tokens=40, priority=10, min_tokens=15),
    ]
    mgr = make_manager(total_ceiling=25, layers=layers)
    result = mgr.fit({"system": "a" * 20, "history": "c" * 40})
    assert result.usage["history"] == 15   # trimmed first, down to its floor
    assert result.usage["system"] == 10    # then system gives up the rest
    assert result.total == 25
    assert result.fits


def test_reserve_shrinks_effective_ceiling():
    mgr = make_manager(total_ceiling=100, reserve=30)
    assert mgr.effective_ceiling == 70
    result = mgr.fit({"rag": "d" * 60, "history": "c" * 40})
    assert result.total <= 70


# -- list / chunk layers ----------------------------------------------------


def test_chunk_list_keeps_prefix_and_drops_tail():
    layers = [Layer("rag", max_tokens=25, priority=10)]
    mgr = make_manager(total_ceiling=100, layers=layers)
    result = mgr.fit({"rag": ["a" * 10, "b" * 10, "c" * 10]})
    # 10 + 10 fit (20); third chunk partially truncated to 5.
    kept = result.content["rag"]
    assert kept[0] == "a" * 10
    assert kept[1] == "b" * 10
    assert kept[2] == "c" * 5
    assert result.usage["rag"] == 25


def test_chunk_list_within_budget_is_untouched():
    layers = [Layer("rag", max_tokens=100, priority=10)]
    mgr = make_manager(total_ceiling=100, layers=layers)
    result = mgr.fit({"rag": ["a" * 10, "b" * 10]})
    assert result.content["rag"] == ["a" * 10, "b" * 10]
    assert result.usage["rag"] == 20


# -- determinism ------------------------------------------------------------


def test_fit_is_deterministic():
    mgr = make_manager(total_ceiling=55)
    payload = {
        "system": "a" * 20,
        "question": "b" * 20,
        "history": "c" * 40,
        "rag": "d" * 60,
    }
    first = mgr.fit(payload)
    second = mgr.fit(payload)
    assert first.usage == second.usage
    assert first.total == second.total <= 55
