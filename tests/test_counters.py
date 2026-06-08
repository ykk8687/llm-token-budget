import pytest

from token_budget import ApproximateCounter, CallableCounter, TokenCounter


def test_approximate_counter_basic():
    counter = ApproximateCounter(chars_per_token=4)
    assert counter.count("") == 0
    assert counter.count("abcd") == 1
    assert counter.count("a" * 40) == 10


def test_approximate_counter_rounds_and_floors_at_one():
    counter = ApproximateCounter(chars_per_token=4)
    # 2 chars / 4 -> 0.5 -> rounds to a minimum of 1 for non-empty text
    assert counter.count("ab") == 1


def test_approximate_counter_custom_ratio_for_cjk():
    counter = ApproximateCounter(chars_per_token=1.5)
    assert counter.count("你好世界") == round(4 / 1.5)


def test_approximate_counter_rejects_bad_ratio():
    with pytest.raises(ValueError):
        ApproximateCounter(chars_per_token=0)


def test_callable_counter_wraps_any_function():
    counter = CallableCounter(lambda t: len(t.split()))
    assert counter.count("one two three") == 3
    assert counter.count("") == 0


def test_counters_satisfy_protocol():
    assert isinstance(ApproximateCounter(), TokenCounter)
    assert isinstance(CallableCounter(len), TokenCounter)
