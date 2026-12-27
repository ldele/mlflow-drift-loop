"""Scoring the loop on the hours each model really served.

The published premium scores a run on its 14-day monitor window. Runs are seven
days apart, so the first window credited to a promoted model is half exam week:
seven days it did not serve, on which it was chosen for doing well. A week here is
the seven days between two runs, scored with the model that was in service
throughout. Weeks do not overlap, so no hour counts twice either.

``replay`` is the loop's own rules without the tracking store: same fits, alarms
and exam, in memory, so fifteen cities replay in about a minute. It covers the
loop as it ships (the ratio alarm, the skill floor and the point-estimate exam)
and refuses a configuration that switches on anything else.
``scripts/correction.py`` holds it to the committed replays before reading
anything from it.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from driftloop.config import FEATURES, TARGET, LoopConfig, ReplayWindows
from driftloop.data.base import DataSource
from driftloop.loop import fit_for
from driftloop.model import TrainedModel, rmse
from driftloop.retrospect import climatology_prediction, climatology_skill

DAY = pd.Timedelta(1, unit="D")


@dataclass
class Run:
    """One scheduled run, and the model that had served the week before it."""

    as_of: pd.Timestamp
    served: int
    retrained: bool = False
    promoted: int | None = None      # the version promoted at this run
    exam_margin: float = float("nan")


@dataclass
class Replay:
    runs: list[Run] = field(default_factory=list)
    models: dict[int, TrainedModel] = field(default_factory=dict)
    fit_seconds: list[float] = field(default_factory=list)


def _timed_fit(rows: pd.DataFrame, cfg: LoopConfig, out: Replay) -> TrainedModel:
    started = time.process_time()
    trained = fit_for(rows, cfg)
    out.fit_seconds.append(time.process_time() - started)
    return trained


def replay(source: DataSource, cfg: LoopConfig, plan: ReplayWindows) -> Replay:
    """Every run of ``plan`` under ``cfg``. Version 1 is the first model; a version is
    numbered when it is trained, as the registry numbers it, promoted or not."""
    unsupported = (cfg.recertify_days, cfg.probation_days, cfg.promotion_confidence)
    if any(value is not None for value in unsupported):
        raise ValueError("replay covers the loop as it ships: no re-certification, "
                         "probation or confidence gate")
    out = Replay()
    out.models[1] = _timed_fit(
        source.get_data(plan.champion_train_start, plan.champion_train_end), cfg, out)
    champion = 1
    as_of = plan.first_run
    while as_of <= plan.last_run:
        run = Run(as_of=as_of, served=champion)
        model = out.models[champion]
        start = as_of - cfg.monitor_days * DAY
        monitor = source.get_data(start, as_of)
        error = rmse(model.pipeline, monitor)
        run.retrained = error / model.baseline_rmse > cfg.perf_drift_threshold
        if cfg.skill_floor is not None:
            skill = climatology_skill(source, monitor, start, source.forecast_lead_days, error)
            run.retrained |= not pd.isna(skill) and skill < cfg.skill_floor
        if run.retrained:
            exam_start = as_of - cfg.holdout_days * DAY
            challenger = _timed_fit(
                source.get_data(as_of - cfg.challenger_train_days * DAY, exam_start), cfg, out)
            version = max(out.models) + 1
            out.models[version] = challenger
            exam = source.get_data(exam_start, as_of)
            old, new = rmse(model.pipeline, exam), rmse(challenger.pipeline, exam)
            run.exam_margin = 1 - new / old
            if new < old * (1 - cfg.promotion_margin):
                run.promoted = champion = version
        out.runs.append(run)
        as_of += plan.step_days * DAY
    return out


def _mse(actual: np.ndarray, predicted: np.ndarray) -> float:
    return float(np.mean((actual - predicted) ** 2))


def weeks(source: DataSource, cfg: LoopConfig, found: Replay, step_days: int = 7) -> pd.DataFrame:
    """One row per week, ``[as_of - step, as_of)``: the mean squared error of what the loop
    served and of the alternatives it could be compared with, on the same hours.

    - ``served``: the model in service that week;
    - ``frozen``: the first model, never retrained;
    - ``refit``: a model refitted for that week on the loop's own challenger window, no
      alarm and no exam, which is what a weekly calendar would have served;
    - ``recalibrated``: the first model with its level and scale corrected (a straight line
      through its own predictions) on the same rows the refit uses;
    - ``profile``: the 30-day daily profile, which uses no weather at all.

    Nothing reads past the run that starts the week.
    """
    first = found.models[1].pipeline
    rows = []
    for run in found.runs:
        start = run.as_of - step_days * DAY
        hours = source.get_data(start, run.as_of)
        recent = source.get_data(start - cfg.challenger_train_days * DAY,
                                 start - cfg.holdout_days * DAY)
        actual = hours[TARGET].to_numpy(float)
        frozen = first.predict(hours[FEATURES])
        slope, level = np.polyfit(first.predict(recent[FEATURES]), recent[TARGET], 1)
        profile = climatology_prediction(source, hours, start, source.forecast_lead_days)
        rows.append({
            "week_start": start, "version": run.served, "hours": len(hours),
            "mean_pm25": float(actual.mean()),
            "served": _mse(actual, found.models[run.served].pipeline.predict(hours[FEATURES])),
            "frozen": _mse(actual, frozen),
            "refit": _mse(actual, fit_for(recent, cfg).pipeline.predict(hours[FEATURES])),
            "recalibrated": _mse(actual, level + slope * frozen),
            "profile": _mse(actual, profile),
        })
    return pd.DataFrame(rows)


def pooled_improvement(served: np.ndarray, frozen: np.ndarray) -> float:
    """Percent less RMSE over every hour of the weeks, from weekly mean squared errors.

    Unlike the median of weekly ratios it weighs a week by the size of its error, so it
    answers "how much error did the city avoid" rather than "how did a typical week go".
    """
    total = float(np.sum(frozen))
    return float((1 - np.sqrt(np.sum(served) / total)) * 100) if total > 0 else float("nan")


def delivered(source: DataSource, found: Replay, step_days: int = 7) -> list[dict]:
    """Each promotion's exam margin beside what it delivered on the weeks it served.

    The delivered margin is the winner against the model it replaced, both scored on the
    winner's own weeks, by the median weekly RMSE as in ``retrospect._gate_calibration``.
    Its first window there is half exam week; here the exam week is not counted. A
    promotion at the last run served no week of the replay and is left out.
    """
    out = []
    for i, run in enumerate(found.runs):
        if run.promoted is None:
            continue
        served = []
        for later in found.runs[i + 1:]:
            if later.served != run.promoted:
                break
            served.append(source.get_data(later.as_of - step_days * DAY, later.as_of))
        if not served:
            continue
        new, old = (float(np.median([rmse(found.models[v].pipeline, w) for w in served]))
                    for v in (run.promoted, run.served))
        out.append({"as_of": run.as_of, "weeks_served": len(served),
                    "exam_margin": run.exam_margin, "delivered_margin": 1 - new / old})
    return out
