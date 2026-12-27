"""The data section describes the hours the replay read, and splits them where training ended."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from driftloop.config import DRIFT_FEATURES
from driftloop.explore import describe

END = pd.Timestamp("2025-01-15")


def _frame() -> pd.DataFrame:
    """Four weeks: two clean and mild, then two dirty and hot, the temperature link reversed."""
    stamps = pd.date_range("2025-01-01", periods=28 * 24, freq="h")
    train = stamps < END
    temperature = np.where(train, np.arange(len(stamps)) % 10, 20 + np.arange(len(stamps)) % 10).astype(float)
    frame = pd.DataFrame({"timestamp": stamps, **{f: np.arange(len(stamps)) % 7.0 for f in DRIFT_FEATURES}})
    frame["temperature"] = temperature
    frame["pm25"] = np.where(train, 5 + (temperature % 10) / 10, 40 - (temperature % 10) / 10)
    return frame


def test_it_splits_the_hours_where_training_ended():
    found = describe(_frame(), END, 15)
    assert found["train_mean"] < 6 and found["after_mean"] > 39
    assert (found["days_over_train"], found["days_over_after"], found["outside"]) == (0, 100, 100)
    assert found["relation"]["temperature"] == [1.0, -1.0]
    assert (found["hours"], len(found["daily"]["date"])) == (672, 28)


def test_it_counts_missing_and_repeated_hours_apart():
    frame = _frame().drop(index=[100, 101, 102])
    frame = pd.concat([frame, frame.iloc[[5]]])
    found = describe(frame, END, 15)
    assert (found["missing"], found["repeated"]) == (3, 1)


def test_a_training_end_outside_the_data_is_refused():
    with pytest.raises(ValueError):
        describe(_frame(), pd.Timestamp("2026-01-01"), 15)
