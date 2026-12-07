import pytest

from eval.profile import _percentile, _select_test_rows


def test_profile_uses_deterministic_balanced_test_sample():
    rows = [
        {"split": "test", "normalized_category": "paper", "image_id": "paper-1"},
        {"split": "test", "normalized_category": "paper", "image_id": "paper-2"},
        {"split": "test", "normalized_category": "glass", "image_id": "glass-1"},
        {"split": "train", "normalized_category": "glass", "image_id": "train"},
    ]
    first = _select_test_rows(rows, limit=2, seed=7)
    second = _select_test_rows(rows, limit=2, seed=7)
    assert first == second
    assert {row["normalized_category"] for row in first} == {"paper", "glass"}


def test_nearest_rank_percentile_handles_empty_and_repeated_values():
    assert _percentile([], 0.95) is None
    assert _percentile([4.0, 1.0, 2.0, 3.0], 0.95) == 4.0
    with pytest.raises(ValueError):
        _select_test_rows([], limit=0, seed=42)
