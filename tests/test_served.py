"""Scoring the loop on the weeks each model really served."""

from dataclasses import replace

import mlflow
import numpy as np
import pandas as pd
import pytest

from driftloop import served
from driftloop.config import SHIPPED, LoopConfig, ReplayWindows
from driftloop.data import SyntheticSource
from driftloop.loop import bootstrap_champion, run_simulation

PLAN = ReplayWindows(
    champion_train_start=pd.Timestamp("2025-04-01"),
    champion_train_end=pd.Timestamp("2025-07-01"),
    first_run=pd.Timestamp("2025-08-01"),
    last_run=pd.Timestamp("2025-11-28"),
    step_days=7,
)
CFG = LoopConfig(**SHIPPED, experiment_name="served", registered_model_name="served")


@pytest.fixture(scope="module")
def source() -> SyntheticSource:
    return SyntheticSource()


@pytest.fixture(scope="module")
def found(source) -> served.Replay:
    return served.replay(source, CFG, PLAN)


def test_the_replay_decides_what_the_loop_decides(source, found, tmp_path):
    """The one check everything read from `served` rests on: same alarms, same exams, same
    promotions as the loop that logs to MLflow."""
    mlflow.set_tracking_uri(f"sqlite:///{(tmp_path / 'served.db').as_posix()}")
    mlflow.create_experiment("served", artifact_location=(tmp_path / "artifacts").as_uri())
    mlflow.set_experiment("served")
    try:
        bootstrap_champion(source, PLAN.champion_train_start, PLAN.champion_train_end, CFG)
        logged = run_simulation(source, CFG, PLAN.first_run, PLAN.last_run, PLAN.step_days)
    finally:
        mlflow.set_tracking_uri("")

    assert [r.retrained for r in found.runs] == list(logged["retrain_triggered"])
    assert [r.promoted is not None for r in found.runs] == list(
        logged["promotion_decision"] == "promoted")
    assert any(r.promoted for r in found.runs), "a replay that never promotes checks nothing"


def test_a_week_is_credited_to_the_model_in_service_before_the_run(found):
    """The published window credits a new model with its own exam week. This one does not."""
    for earlier, later in zip(found.runs, found.runs[1:]):
        expected = earlier.promoted if earlier.promoted is not None else earlier.served
        assert later.served == expected
    assert found.runs[0].served == 1


def test_no_hour_is_counted_twice(source, found):
    weeks = served.weeks(source, CFG, found)
    gaps = weeks["week_start"].diff().dropna()
    assert (gaps == pd.Timedelta(7, "D")).all()
    assert (weeks["hours"] <= 7 * 24).all()


def test_the_alternatives_read_nothing_past_the_week_they_forecast(source, found, monkeypatch):
    asked = []
    original = source.get_data

    def spy(start, end):
        asked.append((start, end))
        return original(start, end)

    monkeypatch.setattr(source, "get_data", spy)
    one = served.Replay(runs=found.runs[:1], models=found.models)
    served.weeks(source, CFG, one)
    start = found.runs[0].as_of - pd.Timedelta(7, "D")
    assert asked[0] == (start, found.runs[0].as_of), "the week itself, scored and not fitted"
    assert all(end <= start for _, end in asked[1:])


def test_served_and_frozen_are_equal_until_something_is_promoted(source, found):
    weeks = served.weeks(source, CFG, found)
    before = weeks[weeks["version"] == 1]
    assert len(before) and np.allclose(before["served"], before["frozen"])


def test_a_promotion_is_judged_on_the_weeks_it_served(source, found):
    rows = served.delivered(source, found)
    promoted = [i for i, r in enumerate(found.runs) if r.promoted is not None]
    last = len(found.runs) - 1
    assert len(rows) == sum(i < last for i in promoted)
    assert sum(r["weeks_served"] for r in rows) == sum(r.served != 1 for r in found.runs)


def test_a_loop_it_does_not_cover_is_refused(source):
    for setting in ({"recertify_days": 7}, {"probation_days": 14}, {"promotion_confidence": 0.95}):
        with pytest.raises(ValueError, match="as it ships"):
            served.replay(source, replace(CFG, **setting), PLAN)


def test_pooled_improvement_weighs_a_week_by_its_error():
    """Halving the error of the one bad week matters more than doubling a tiny one."""
    frozen, loop = np.array([1.0, 100.0]), np.array([4.0, 25.0])
    assert served.pooled_improvement(loop, frozen) == pytest.approx(
        100 * (1 - np.sqrt(29 / 101)))
    assert np.isnan(served.pooled_improvement(np.zeros(2), np.zeros(2)))
