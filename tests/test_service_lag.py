"""The one-week delay in scripts/service_lag.py hands each week to the model before."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import service_lag as lag  # noqa: E402


def test_a_promoted_model_answers_one_week_later():
    assert lag.answering([1, 1, 4, 4, 5]) == [1, 1, 1, 4, 4]


def test_only_weeks_a_later_model_answered_count():
    first = np.full(6, 10.0)
    model = np.array([1.0, 8.0, 8.0, 8.0, 8.0, 8.0])   # the first week is still model 1's
    found = lag.premium(model, first, [1, 2, 2, 2, 2, 2])
    assert found["n"] == 5
    assert found["point"] == pytest.approx(20.0)
