"""Does a model that has seen every season still need retraining?

    python scripts/full_year_model.py --calibrate   # check the interval on made-up series
    python scripts/full_year_model.py --gate        # fetch the training span, report coverage
    python scripts/full_year_model.py --score       # fetch the test weeks, score, once

Every rule here is fixed by docs/registrations/2026-12-27-full-year-model.md, which is to be
committed before ``--gate`` is run. This file implements that document and decides nothing.
``--gate`` and ``--score`` refuse to fetch until it is committed, and ``--score`` refuses
before the last test week is over or if the training files changed since the gate.

Five forecasts of the same hours, week by week:

- ``frozen``: fitted once on every training hour, told the time of year, never refitted;
- ``expanding``: the same model refitted every week on everything so far;
- ``recent``: the loop's model refitted every week on its own 180-day window;
- ``loop``: the loop as it ships;
- ``profile``: the mean of the last 30 days for that hour, no model.

``frozen_additive``, reported and not scored, is ``frozen`` without the season's say in how
the weather acts. Nothing reads past seven days before the week it forecasts.

Writes outputs/full_year/calibration.json, gate.json, weeks.csv and scores.json.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import t as student  # noqa: E402
from sklearn.model_selection import TimeSeriesSplit  # noqa: E402

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

sys.path[:0] = [str(Path(__file__).resolve().parent)]

import held_out_cities as held  # noqa: E402
import held_out_premium as prem  # noqa: E402

from driftloop import served, stats  # noqa: E402
from driftloop.benchmark import LOOP_ALPHA_GRID  # noqa: E402
from driftloop.config import (  # noqa: E402
    FEATURES, PROFILES, SHIPPED, TARGET, LoopConfig, OpenMeteoConfig, ReplayWindows,
)
from driftloop.data import OpenMeteoSource  # noqa: E402
from driftloop.loop import fit_for  # noqa: E402
from driftloop.model import build_pipeline  # noqa: E402
from driftloop.retrospect import climatology_prediction  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = REPO_ROOT / "outputs" / "full_year"
REGISTRATION = "docs/registrations/2026-12-27-full-year-model.md"
DAY = pd.Timedelta(1, unit="D")

TRAIN_START, TEST_START = pd.Timestamp("2024-02-01"), pd.Timestamp("2026-07-16")
WEEKS = 32
TEST_END = TEST_START + 7 * WEEKS * DAY         # 2027-02-25, exclusive
SCORE_FROM = pd.Timestamp("2027-03-05")         # a week for the archives to fill
GAP_DAYS = 7                                    # the forecast lead, as the loop leaves it

COVERAGE, TEST_COVERAGE, MIN_CITIES = 0.95, 0.90, 10
LEVEL = 0.95        # of the one interval across cities, which is what is scored
CLOSE = 5.0         # percent: an interval inside plus or minus this reads "about equal"

# (X, Y): positive means X forecast better.
COMPARISONS = {"P1": ("frozen", "loop"), "P2": ("expanding", "frozen"), "P3": ("profile", "loop")}
REPORTED = (("frozen", "recent"), ("expanding", "loop"), ("expanding", "recent"),
            ("frozen", "profile"), ("frozen", "frozen_additive"))
ARMS = ("frozen", "expanding", "recent", "loop", "profile", "frozen_additive")

SIMULATIONS, SEED = 4_000, 20261228
TRUE_GAINS = (0.0, 5.0, 10.0)       # percent less RMSE, the same in every made-up city


# --------------------------------------------------------------------------- #
# The model that knows the season                                              #
# --------------------------------------------------------------------------- #


def design(rows: pd.DataFrame, interact: bool = True) -> pd.DataFrame:
    """The loop's inputs, the time of year on a circle, and, with ``interact``, each input
    times both, so that a cold day may mean something else in January than in July."""
    stamps = pd.to_datetime(rows["timestamp"])
    angle = 2 * np.pi * (stamps.dt.dayofyear + stamps.dt.hour / 24) / 365.25
    out = rows[FEATURES].astype(float).copy()
    out["year_sin"], out["year_cos"] = np.sin(angle), np.cos(angle)
    if interact:
        for name in FEATURES:
            for wave in ("year_sin", "year_cos"):
                out[f"{name}*{wave}"] = out[name] * out[wave]
    return out


class SeasonalModel:
    """The loop's scaler and Ridge on ``design``, its penalty tuned once per fit on the
    loop's own grid and forward-chaining folds."""

    def __init__(self, rows: pd.DataFrame, interact: bool = True) -> None:
        self.interact = interact
        x, y = design(rows, interact), rows[TARGET]
        folds = list(TimeSeriesSplit(n_splits=5).split(x))

        def error(alpha: float) -> float:
            return float(np.mean([
                np.sqrt(np.mean((y.iloc[s] - build_pipeline(alpha).fit(
                    x.iloc[f], y.iloc[f]).predict(x.iloc[s])) ** 2)) for f, s in folds]))

        self.alpha = min(LOOP_ALPHA_GRID, key=error)
        self.pipeline = build_pipeline(self.alpha).fit(x, y)

    def predict(self, rows: pd.DataFrame) -> np.ndarray:
        return self.pipeline.predict(design(rows, self.interact))


# --------------------------------------------------------------------------- #
# The arms                                                                     #
# --------------------------------------------------------------------------- #


def score_city(source, train_start=TRAIN_START, test_start=TEST_START, weeks=WEEKS) -> pd.DataFrame:
    """One row per test week: each arm's mean squared error on the same hours."""
    cfg = LoopConfig(**SHIPPED)
    first_cut = test_start - GAP_DAYS * DAY
    plan = ReplayWindows(
        champion_train_start=test_start - cfg.challenger_train_days * DAY,
        champion_train_end=first_cut,
        first_run=test_start + 7 * DAY, last_run=test_start + 7 * weeks * DAY, step_days=7,
    )
    loop = served.replay(source, cfg, plan)
    everything = source.get_data(train_start, first_cut)
    frozen, additive = SeasonalModel(everything), SeasonalModel(everything, interact=False)
    rows = []
    for run in loop.runs:
        start = run.as_of - 7 * DAY
        cut = start - GAP_DAYS * DAY
        hours = source.get_data(start, run.as_of)
        actual = hours[TARGET].to_numpy(float)
        expanding = SeasonalModel(source.get_data(train_start, cut))
        recent = fit_for(source.get_data(start - cfg.challenger_train_days * DAY, cut), cfg)
        predictions = {
            "frozen": frozen.predict(hours),
            "expanding": expanding.predict(hours),
            "recent": recent.pipeline.predict(hours[FEATURES]),
            "loop": loop.models[run.served].pipeline.predict(hours[FEATURES]),
            "profile": climatology_prediction(source, hours, start, source.forecast_lead_days),
            "frozen_additive": additive.predict(hours),
        }
        rows.append({"week_start": start, "hours": len(hours), "version": run.served,
                     **{k: float(np.nanmean((actual - v) ** 2)) for k, v in predictions.items()}})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# The score                                                                    #
# --------------------------------------------------------------------------- #


def city_reading(weeks: pd.DataFrame, x: str, y: str) -> dict:
    """Percent less RMSE for X than Y over every test hour of one city, described with the
    project's 99% interval. Not scored: one city's 32 weeks decide little on their own."""
    pair = [(weeks[k] * weeks["hours"]).to_numpy(float) for k in (x, y)]
    found = stats.block_bootstrap(pair, served.pooled_improvement, alpha=stats.HEADLINE_ALPHA)
    rmse_x, rmse_y = (float(np.sqrt(p.sum() / weeks["hours"].sum())) for p in pair)
    return {"point": found.point, "lo": found.lo, "hi": found.hi,
            "log_ratio": float(np.log(rmse_x / rmse_y)), "ug_m3": rmse_y - rmse_x}


def across(log_ratios) -> dict:
    """The typical city: the mean log error ratio with a Student interval over cities, as
    percent less RMSE. The city is the unit, so a long bad spell in one counts once."""
    values = np.asarray(log_ratios, dtype=float)
    mean, spread = values.mean(), values.std(ddof=1) / np.sqrt(values.size)
    reach = student.ppf(0.5 + LEVEL / 2, values.size - 1) * spread
    point, lo, hi = (float(100 * (1 - np.exp(v))) for v in (mean, mean + reach, mean - reach))
    reading = ("better" if lo > 0 else "worse" if hi < 0 else "not shown")
    return {"point": point, "lo": lo, "hi": hi, "reading": reading,
            "about_equal": bool(-CLOSE < lo and hi < CLOSE),
            "cities_better": int((values < 0).sum()), "cities": int(values.size)}


def score(cities: dict[str, pd.DataFrame]) -> dict:
    """Every comparison across cities and in each, and the three predictions."""
    void = len(cities) < MIN_CITIES
    pairs = {**COMPARISONS, **{f"{x}_vs_{y}": (x, y) for x, y in REPORTED}}
    each = {name: {city: city_reading(weeks, x, y) for city, weeks in cities.items()}
            for name, (x, y) in pairs.items()}
    overall = {name: across([c["log_ratio"] for c in rows.values()]) for name, rows in each.items()}
    holds = {"P1": overall["P1"]["reading"] == "better", "P2": overall["P2"]["reading"] != "better",
             "P3": overall["P3"]["reading"] == "better"}
    return {"void": void, "cities": len(cities), "across": overall,
            "predictions": {k: "void" if void else "held" if v else "failed"
                            for k, v in holds.items()},
            "each": each}


# --------------------------------------------------------------------------- #
# The interval, checked on made-up series                                      #
# --------------------------------------------------------------------------- #


def _walk(noise: np.ndarray, rho: np.ndarray, sd: np.ndarray) -> np.ndarray:
    """Weekly series per city, (runs, cities, weeks), each week leaning on the last."""
    out = noise.copy()
    for week in range(1, noise.shape[2]):
        out[..., week] = rho * out[..., week - 1] + np.sqrt(1 - rho ** 2) * out[..., week]
    return sd[:, None] * out


def calibrate() -> dict:
    """How often the interval across cities clears zero, with nothing there and with a gain.

    Each made-up city takes its level, spread and week-to-week correlation from the published
    weeks of a real one (outputs/correction/weeks.csv), for the first model against a weekly
    refit. ``shared`` is how much cities' weeks move together: none, and as measured there.
    """
    weeks = pd.read_csv(REPO_ROOT / "outputs" / "correction" / "weeks.csv")
    weeks = weeks[weeks["city"] != PROFILES["openmeteo"].label]
    weeks = weeks.assign(level=np.log(weeks["frozen"]),
                         ratio=np.log(weeks["refit"] / weeks["frozen"]))
    likeness = {k: {} for k in ("level", "ratio")}
    for key, store in likeness.items():
        groups = [g[key].to_numpy() for _, g in weeks.groupby("city", sort=False)]
        store["rho"] = np.array([stats.lag1_autocorrelation(g) for g in groups])
        store["sd"] = np.array([g.std() for g in groups])
    together = weeks.pivot_table(index="week_start", columns="city", values="ratio").corr(
        min_periods=12).to_numpy()
    measured = float(np.nanmean(together[~np.eye(len(together), dtype=bool)]))
    count = len(likeness["level"]["rho"])

    rows = []
    for shared in (0.0, max(0.0, measured)):
        rng = np.random.default_rng(SEED)

        def noise() -> np.ndarray:
            own = rng.normal(size=(SIMULATIONS, count, WEEKS))
            common = rng.normal(size=(SIMULATIONS, 1, WEEKS))
            return np.sqrt(shared) * common + np.sqrt(1 - shared) * own

        level = _walk(noise(), **likeness["level"])
        ratio = _walk(noise(), **likeness["ratio"])
        # Exchangeable halves: with no gain, neither arm can be told from the other.
        x, y = np.exp(level + ratio / 2).sum(2), np.exp(level - ratio / 2).sum(2)
        for gain in TRUE_GAINS:
            logs = 0.5 * np.log(x / y) + np.log(1 - gain / 100)
            readings = [across(run)["reading"] for run in logs]
            rows.append({"shared": round(shared, 3), "true_gain_pct": gain,
                         "better_pct": 100 * readings.count("better") / SIMULATIONS,
                         "worse_pct": 100 * readings.count("worse") / SIMULATIONS})
    return {"cities": count, "weeks": WEEKS, "simulations": SIMULATIONS,
            "shared_measured": measured, "table": rows}


# --------------------------------------------------------------------------- #
# The data                                                                     #
# --------------------------------------------------------------------------- #


def places() -> list[tuple[str, OpenMeteoConfig]]:
    """The fourteen: the six without Kraków, whose later weeks the live loop read, and the nine."""
    out = [(PROFILES[k].label, PROFILES[k].location) for k in prem.SIX if k != "openmeteo"]
    walked = [e["slug"] for e in json.loads((REPO_ROOT / "outputs" / "held_out" / "candidates.json")
              .read_text(encoding="utf-8")) if e["status"] == "walked"]
    by_slug = {c.slug: c for c in held.CANDIDATES}
    for slug in walked:
        c = by_slug[slug]
        out.append((c.name, OpenMeteoConfig(name=c.name, country=c.country, latitude=c.latitude,
                                            longitude=c.longitude)))
    return out


class Joined:
    """The training file and the test file of one city, read as one source."""

    def __init__(self, *parts: OpenMeteoSource) -> None:
        self.forecast_lead_days = parts[0].forecast_lead_days
        self._rows = pd.concat([p.timeline() for p in parts], ignore_index=True)

    def get_data(self, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
        stamps = self._rows["timestamp"]
        return self._rows[(stamps >= start) & (stamps < end)].reset_index(drop=True)


def span(location: OpenMeteoConfig, start: pd.Timestamp, end: pd.Timestamp) -> OpenMeteoSource:
    """The source for ``[start, end)``. The API's end date is inclusive."""
    return OpenMeteoSource(replace(location, origin=start, horizon=end - DAY))


def coverage(rows: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> float:
    inside = rows["timestamp"].between(start, end, inclusive="left")
    return float(inside.sum() / ((end - start) / pd.Timedelta(1, unit="h")))


def committed(path: str = REGISTRATION, root: Path = REPO_ROOT) -> bool:
    """Whether the registration is in the history and unchanged since."""
    def git(*args: str) -> str:
        return subprocess.run(["git", *args], cwd=root, capture_output=True, text=True,
                              check=True).stdout.strip()
    return bool(git("log", "-1", "--format=%h", "--", path)) and not git(
        "status", "--porcelain", "--", path)


def gate() -> dict:
    out = {}
    for name, location in places():
        source = span(location, TRAIN_START, TEST_START)
        share = coverage(source.timeline(), TRAIN_START, TEST_START)
        out[name] = {"coverage": share, "enters": share >= COVERAGE,
                     "sha256": held.sha256(source._cache_path())}
        print(f"  {name:13s} {100 * share:5.1f}% {'enters' if share >= COVERAGE else 'left out'}")
    return out


def _score_job(args: tuple) -> tuple[str, pd.DataFrame, float]:
    name, location = args
    train, test = span(location, TRAIN_START, TEST_START), span(location, TEST_START, TEST_END)
    share = coverage(test.timeline(), TEST_START, TEST_END)
    return name, score_city(Joined(train, test)) if share >= TEST_COVERAGE else None, share


def _write(name: str, value: dict) -> None:
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    (OUTPUTS / name).write_text(json.dumps(value, indent=1) + "\n", encoding="utf-8", newline="\n")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group(required=True)
    for name in ("calibrate", "gate", "score"):
        mode.add_argument(f"--{name}", action="store_true")
    parser.add_argument("--jobs", type=int, default=8)
    args = parser.parse_args()

    if args.calibrate:
        found = calibrate()
        _write("calibration.json", found)
        print(json.dumps(found, indent=1))
        return 0
    if not committed():
        print(f"{REGISTRATION} is not committed: nothing is fetched")
        return 1
    if args.gate:
        found = gate()
        _write("gate.json", found)
        entering = sum(c["enters"] for c in found.values())
        print(f"{entering} of {len(found)} cities enter; {MIN_CITIES} needed")
        return 0 if entering >= MIN_CITIES else 1

    if pd.Timestamp.now() < SCORE_FROM:
        print(f"the test weeks are scored once, from {SCORE_FROM.date()}: nothing is fetched")
        return 1
    passed = json.loads((OUTPUTS / "gate.json").read_text(encoding="utf-8"))
    work = []
    for name, location in places():
        if not passed[name]["enters"]:
            continue
        path = span(location, TRAIN_START, TEST_START)._cache_path()
        if held.sha256(path) != passed[name]["sha256"]:
            print(f"{name}: the training file changed since the gate: nothing is scored")
            return 1
        span(location, TEST_START, TEST_END).timeline()
        work.append((name, location))
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        found = list(pool.map(_score_job, work))
    cities = {name: weeks for name, weeks, _ in found if weeks is not None}
    result = {"test_coverage": {name: share for name, _, share in found}, **score(cities)}
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    pd.concat([w.assign(city=c) for c, w in cities.items()]).to_csv(
        OUTPUTS / "weeks.csv", index=False, float_format="%.4f", lineterminator="\n")
    _write("scores.json", result)
    print(json.dumps({k: v for k, v in result.items() if k != "each"}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
