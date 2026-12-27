"""Emit site/data.json for the GitHub Pages dashboard.

The page itself (site/index.html + site/app.js) is committed static source that
fetches this JSON and renders the interactive Plotly charts client-side. So this
script's only job is to distill each profile's MLflow backend down to plain data
-- which also means the published data is directly inspectable at
`…/mlflow-drift-loop/data.json`.

Reads only metrics/tags (no artifact files), so it needs nothing but the sqlite
backends and is immune to the absolute-artifact-path issue.

    python scripts/build_site.py            # -> site/data.json
"""

from __future__ import annotations

import inspect
import json
import sys
import unicodedata
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
from mlflow.tracking import MlflowClient

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from driftloop import guides, heartbeat, retrospect, split, stats, tracking  # noqa: E402
from driftloop.config import DRIFT_FEATURES, FEATURES, PROFILES  # noqa: E402
from driftloop.data import OpenMeteoSource  # noqa: E402
from driftloop.explore import describe  # noqa: E402

OUT = REPO_ROOT / "site"

# How far past a promotion a version's decay curve is followed. Longer than any
# model here served, on purpose: the interesting part of the curve is
# what a model *would* have done had it stayed, which is the counterfactual the
# loop never computes for itself.
DECAY_WEEKS = 26

# The WHO guideline for a day's mean PM2.5, in µg/m³ (2021).
WHO_24H = 15

# Which sources the published page shows, in order. Real data only; the
# synthetic world stays an offline correctness proof (tests and sweep_knobs).
#
# Ordered as an argument rather than geographically: Kraków states the case,
# Santiago answers "is this just northern winter?", and the rest walk down the
# scale of what retraining is worth, from Delhi through Johannesburg's and
# Melbourne's smaller gains to Los Angeles, where nothing is shown.
DISPLAY_ORDER = [
    "openmeteo",
    "openmeteo_santiago",
    "openmeteo_delhi",
    "openmeteo_joburg",
    "openmeteo_melbourne",
    "openmeteo_la",
]

# The live schedule is not a city and is not comparable to one: it is the same
# Kraków data with one cycle appended at a time, a handful of cycles against
# Kraków's 48. It gets a status block in the section on the machinery rather than
# a place in the city selector, where it would invite that comparison.
SCHEDULE_KEY = "scheduled"

# Templates, not prose. Every number a city's story quotes is a `{placeholder}`
# filled from that city's own run and benchmark output at build time, on the same
# rule the method block follows: introspected rather than retyped.
#
# Only what a re-run cannot change stays hardcoded: geography, season, and why a
# city was chosen. A sentence a re-run could falsify belongs in a placeholder,
# and that includes the verdict: `{retrain_value}` reads the interval, so a
# story cannot call a result a gain after a re-run has moved it across zero.
# See _story_facts for the available names.
STORY = {
    "openmeteo": "The city this started with. Kraków sits in a valley, and winter coal heating "
    "fills it with smog that cannot escape. The model's error runs from {rmse_first} to "
    "{rmse_peak} µg/m³. The loop trains {retrains} challengers in {runs} weeks and promotes "
    "{promotions}. {retrain_value}",
    "openmeteo_delhi": "The violent one. The monsoon cleans Delhi's air by September, then crop "
    "stubble is burned, the winter air stops moving and pollution triples. The model's error "
    "runs from {rmse_first} to {rmse_peak} µg/m³. {retrain_value}",
    "openmeteo_la": "The control. Los Angeles was picked for summer smog, but its pollution "
    "peaks in November and moves only 1.9× against Delhi's 3×. The loop trains {retrains} "
    "challengers in {runs} weeks and promotes {promotions}. {retrain_value}",
    "openmeteo_santiago": "Kraków's twin, half a year out of step. Santiago sits in a bowl that "
    "traps winter air the same way, and its winter is June. The model's error runs from "
    "{rmse_first} to {rmse_peak} µg/m³. The loop trains {retrains} challengers in {runs} weeks "
    "and promotes {promotions}. {retrain_value}",
    "openmeteo_joburg": "Where the promotion exam turns most models away. Highveld winter nights "
    "trap coal and wood smoke, and the model's error climbs from {rmse_first} to {rmse_peak} "
    "µg/m³. The loop trains {retrains} challengers in {runs} weeks and promotes {promotions}. "
    "{retrain_value}",
    "openmeteo_melbourne": "Clean air does not mean a stable model. Melbourne stays near the WHO "
    "guideline all year, yet winter wood smoke swings its air 3.1× and the model's error reaches "
    "{perf_peak}× where it started. {retrain_value}",
    "synthetic": "A simulated city with a dial for how far the data shifts, to show the alarms "
    "fire when something has changed and only then.",
    "scheduled": "Not a city. This is the Kraków data with one check added by a scheduled job "
    "every Monday until 2026-11-23, to show the loop keeps running with nobody starting it.",
}

# Human-readable position of the served champion in the benchmark table, so a
# story can say where it placed without a re-run silently making that a lie.
_ORDINALS = {2: "second", 3: "third", 4: "fourth", 5: "fifth", 6: "sixth"}
_WORDS = {2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven",
          8: "eight", 9: "nine", 10: "ten", 11: "eleven", 12: "twelve"}


def _count(n: int) -> str:
    """Small counts read as words in prose; larger ones stay numerals."""
    return _WORDS.get(n, str(n))


def _pct(value: float) -> str:
    """A signed percentage with a real minus sign, and no sign at all on zero.

    "+0.0%" is what the arithmetic produces when retraining breaks exactly even,
    and it reads as a gain that rounded away rather than as a wash.
    """
    if abs(value) < 0.05:
        return "0.0%"
    return f"{'+' if value > 0 else '−'}{abs(value):.1f}%"


def _interval(ci: dict | None) -> str:
    """An interval as prose: "[−15, +28]". Empty string where there is none."""
    if not ci:
        return ""
    return f"[{_pct(ci['lo'])}, {_pct(ci['hi'])}]".replace("%", "")


def _story_facts(runs: pd.DataFrame, retr: pd.DataFrame, prom: pd.DataFrame,
                 benchmark: dict | None, retraining: dict | None = None,
                 intervals: dict | None = None) -> dict[str, str]:
    """Every number a story is allowed to quote, derived from that city's run."""
    rmse = runs.get("metrics.champion_rmse")
    perf = runs.get("metrics.perf_drift_ratio")
    facts = {
        "runs": str(len(runs)),
        "retrains": _count(len(retr)),
        "promotions": _count(len(prom)),
        "psi_peak": f"{runs['metrics.data_drift_psi'].max():.2f}",
        "rmse_first": "—" if rmse is None else f"{rmse.iloc[0]:.1f}",
        "rmse_peak": "—" if rmse is None else f"{rmse.max():.1f}",
        "rmse_last": "—" if rmse is None else f"{rmse.iloc[-1]:.1f}",
        "perf_peak": "—" if perf is None else f"{perf.max():.2f}",
    }

    if benchmark and benchmark.get("scored"):
        scored = sorted(benchmark["scored"], key=lambda s: s["median_rmse"])
        names = [s["name"] for s in scored]
        served = next((s for s in scored if s["name"] == "champion_served"), None)
        frozen = next((s for s in scored if s["name"] == "champion_frozen"), None)
        if served and frozen:
            facts["retrain_gain"] = _pct((1 - served["median_rmse"] / frozen["median_rmse"]) * 100)
        if "champion_served" in names:
            place = names.index("champion_served") + 1
            facts["rank_phrase"] = (
                f"the lowest-error predictor of the {_count(len(names))} scored"
                if place == 1
                else f"{_ORDINALS.get(place, f'{place}th')} of the {_count(len(names))} scored"
            )

    # The paired reading, which is what a story should quote when the unpaired
    # one is dragged to zero by windows in which nothing had been retrained yet.
    if retraining and "when_it_served" in retraining:
        facts["retrain_acted"] = _pct(retraining["when_it_served"])
        facts["acted_weeks"] = str(retraining.get("served_windows", ""))
        facts["win_rate"] = f"{retraining.get('served_win_rate', 0):.0f}%"

    # A story may quote an estimate only alongside its interval, and may call it
    # a finding only where that interval clears zero. Two of the six do not.
    acted_ci = (intervals or {}).get("when_it_served") or {}
    facts["retrain_acted_ci"] = _interval(acted_ci)
    facts["retrain_gain_ci"] = _interval((intervals or {}).get("across_replay"))
    if acted_ci:
        facts["retrain_verdict"] = (
            "clear of zero" if acted_ci.get("excludes_zero")
            else "not distinguishable from zero"
        )
        facts["effective_n"] = f"{acted_ci.get('n_effective', 0):.0f}"
    if acted_ci and "retrain_acted" in facts:
        facts["retrain_value"] = _retrain_value(facts, acted_ci)
    return facts


def _retrain_value(facts: dict[str, str], acted_ci: dict) -> str:
    """The one sentence a story says about what retraining was worth.

    The verdict is read from the interval, never typed: "cut" only where the
    whole range is above zero, "raised" only where it is all below.
    """
    weeks = (
        f"In the median of the {facts['acted_weeks']} weeks a retrained model was serving, "
        f"retraining"
    )
    if not acted_ci.get("excludes_zero"):
        return (
            f"{weeks} changed the error by {facts['retrain_acted']} "
            f"{facts['retrain_acted_ci']} against the first model, where plus is an improvement. "
            f"The 99% interval includes zero, so no effect is shown."
        )
    point = float(facts["retrain_acted"].replace("−", "-").rstrip("%"))
    low, high = sorted((abs(acted_ci["lo"]), abs(acted_ci["hi"])))
    verb = "cut" if acted_ci["lo"] > 0 else "raised"
    return (
        f"{weeks} {verb} the error by {abs(point):.1f}% against the first model "
        f"(99% interval {low:.1f} to {high:.1f})."
    )


def _render_story(key: str, facts: dict[str, str]) -> str:
    """Fill a story template, refusing to publish one with a hole in it."""
    template = STORY[key]
    try:
        return template.format(**facts)
    except KeyError as exc:  # a placeholder with nothing to fill it
        raise SystemExit(
            f"story for {key!r} wants {exc} but the run did not produce it; "
            f"available: {sorted(facts)}"
        ) from exc


def _floats(series) -> list[float | None]:
    """JSON can't hold NaN; map it to null (Plotly renders a gap)."""
    return [None if pd.isna(v) else float(v) for v in series]


def _dates(series) -> list[str]:
    return pd.to_datetime(series).dt.strftime("%Y-%m-%d").tolist()


def load_runs(db: str, experiment: str) -> pd.DataFrame:
    tracking.setup(experiment, db)
    df = mlflow.search_runs(experiment_names=[experiment], order_by=["attributes.start_time ASC"])
    if df.empty or "tags.cycle_type" not in df:
        return pd.DataFrame()
    df = df[df["tags.cycle_type"] == "monitor"].copy()
    if df.empty:
        return df
    df["as_of"] = pd.to_datetime(df["params.as_of"])
    return df.sort_values("as_of").reset_index(drop=True)


def load_versions(db: str, experiment: str, model: str) -> pd.DataFrame:
    tracking.setup(experiment, db)
    client = MlflowClient()
    try:
        versions = client.search_model_versions(f"name='{model}'")
    except Exception:
        return pd.DataFrame()
    rows = []
    for mv in versions:
        row = {"version": int(mv.version), "train_end": pd.to_datetime(mv.tags.get("train_end"))}
        for name in [*FEATURES, "intercept"]:
            row[f"coef_{name}"] = float(mv.tags.get(f"coef_{name}", "nan"))
        rows.append(row)
    return pd.DataFrame(rows).sort_values("version").reset_index(drop=True)


def retrospective_block(key: str, runs: pd.DataFrame) -> dict | None:
    """Everything that needs models scored on windows they never served.

    Needs the city's raw data, so it is built only for profiles tied to a place.
    The live schedule fetches a rolling window rather than a fixed cached span,
    so it gets no block and the page drops those cards -- the same way it already
    drops the benchmark card for a profile that has not been benchmarked.
    """
    from driftloop.data import replayable_source  # noqa: E402

    profile = PROFILES[key]
    location = profile.location
    source = replayable_source(profile)
    if source is None or location is None or "tags.champion_version" not in runs:
        return None

    cfg = profile.loop
    tracking.setup(cfg.experiment_name, profile.db_filename)
    models = retrospect.registered_models(MlflowClient(), cfg.registered_model_name)
    if not models:
        return None

    # The gate calibration reads the holdout metrics off these rows, so the whole
    # frame is passed through rather than just the two columns build() indexes on.
    frame = runs.copy()
    frame["champion_version"] = runs["tags.champion_version"].astype(int)
    retro = retrospect.build(
        source, frame, models, cfg.monitor_days, location.forecast_lead_days, cfg.promotion_margin
    )
    if not retro.as_of:
        return None

    as_of = _dates(pd.Series(retro.as_of))

    # One decay curve per version that served, aligned on weeks since it
    # took over. Followed past its retirement where the data allows, so a curve
    # that keeps falling after the model was replaced shows what keeping it would
    # have cost. Versions that were trained and rejected never served and are not
    # plotted -- they have no service life to decay through.
    step_days = max(1, (retro.as_of[1] - retro.as_of[0]).days) if len(retro.as_of) > 1 else 7
    decay = []
    for version, promoted in sorted(retro.promoted_at.items()):
        # Week 0 is the first run *after* the promotion, for the same reason the
        # gate calibration starts there: the window at the promotion itself
        # overlaps the challenger's own training data.
        start = retro.as_of.index(promoted) + 1
        end = min(len(retro.as_of), start + DECAY_WEEKS)
        if start >= end:
            continue
        served = sum(1 for v in retro.champion_version[start:] if v == version)
        decay.append(
            {
                "version": int(version),
                "promoted": promoted.strftime("%Y-%m-%d"),
                "weeks": [round((i - start) * step_days / 7.0, 2) for i in range(start, end)],
                "skill": _floats(pd.Series(retro.version_skill[version][start:end])),
                "served_weeks": round(served * step_days / 7.0, 1),
            }
        )

    latest_version = retro.champion_version[-1]
    latest_model = models.get(latest_version)
    importance: dict | None = None
    if latest_model is not None:
        window = source.get_data(
            retro.as_of[-1] - pd.Timedelta(cfg.monitor_days, unit="D"), retro.as_of[-1]
        )
        if not window.empty:
            ranked = sorted(
                latest_model.importance(window).items(), key=lambda kv: kv[1], reverse=True
            )
            # The two clock terms are folded into one entry: separately they are
            # half a daily cycle each and neither number means anything alone.
            weather = [(f, v) for f, v in ranked if f in DRIFT_FEATURES]
            clock = sum(v for f, v in ranked if f not in DRIFT_FEATURES)
            rows = [*weather, ("hour of day", clock)]
            rows.sort(key=lambda kv: kv[1], reverse=True)
            importance = {
                "features": [f for f, _ in rows],
                "values": [round(v, 3) for _, v in rows],
                "version": int(latest_version),
            }

    bootstrap = models[min(models)]
    return {
        "as_of": as_of,
        "retraining": retrospect.retraining_value(retro),
        # The interval on each of those, so the page can say which are findings.
        # The README and evaluation.md report intervals, and a site publishing
        # the same numbers bare would contradict them.
        "retraining_ci": {
            key: interval.to_dict()
            for key, interval in retrospect.retraining_uncertainty(retro).items()
        },
        "skill": {
            "champion": _floats(pd.Series(retro.champion_skill)),
            "climatology_rmse": _floats(pd.Series(retro.climatology_rmse)),
            "champion_rmse": _floats(pd.Series(retro.champion_rmse)),
            "climatology_days": retrospect.CLIMATOLOGY_DAYS,
        },
        "decay": decay,
        # The trigger in µg/m³ rather than as a ratio. Same units as the error it
        # is compared against, so the bar's staircase is visible: it steps up at
        # every promotion and never comes back down.
        "trigger": {
            "rmse": _floats(runs["metrics.champion_rmse"]),
            "bar": _floats(runs["metrics.champion_baseline_rmse"] * cfg.perf_drift_threshold),
            "baseline": _floats(runs["metrics.champion_baseline_rmse"]),
        },
        "factors": {
            "features": {f: _floats(pd.Series(v)) for f, v in retro.feature_means.items()},
            "target": _floats(pd.Series(retro.target_mean)),
            "trained_on": retrospect.training_window_stats(source, bootstrap, cfg.monitor_days),
            "bootstrap_train": [
                bootstrap.train_start.strftime("%Y-%m-%d"),
                bootstrap.train_end.strftime("%Y-%m-%d"),
            ],
        },
        "importance": importance,
        "gate": [
            {
                "version": g["version"],
                "replaced": g["replaced"],
                "as_of": g["as_of"].strftime("%Y-%m-%d"),
                "exam": round(g["exam_margin"], 4),
                # On the days it served, its own exam week left out (docs/DECISIONS.md D7).
                "delivered": round(g["delivered_served"], 4),
                "weeks": g["weeks_served"],
            }
            for g in retro.gate
            if not pd.isna(g["exam_margin"]) and not pd.isna(g["delivered_served"])
        ],
    }


def profile_data(key: str) -> dict | None:
    profile = PROFILES[key]
    cfg = profile.loop
    runs = load_runs(profile.db_filename, cfg.experiment_name)
    if runs.empty:
        return None
    versions = load_versions(profile.db_filename, cfg.experiment_name, cfg.registered_model_name)

    meta_path = REPO_ROOT / "outputs" / profile.meta_filename
    drift_date = None
    if meta_path.exists():
        drift_date = json.loads(meta_path.read_text(encoding="utf-8")).get("drift_date")

    retr = runs[runs["tags.retrain_triggered"] == "True"]
    prom = runs[runs["tags.promotion_decision"] == "promoted"]
    if "metrics.challenger_rmse" in runs.columns:
        judged = runs.dropna(subset=["metrics.challenger_rmse"])
    else:
        judged = runs.iloc[:0]
    latest = runs.iloc[-1]

    coef = None
    if not versions.empty and not versions["coef_temperature"].isna().all():
        coef = {"train_end": _dates(versions["train_end"])}
        for f in [*FEATURES, "intercept"]:
            coef[f] = _floats(versions[f"coef_{f}"])

    # Written by scripts/benchmark.py. Absent until that has run, which is fine:
    # the page drops the card rather than inventing numbers for it.
    bench_path = REPO_ROOT / "outputs" / f"benchmark_{key}.json"
    benchmark = json.loads(bench_path.read_text(encoding="utf-8")) if bench_path.exists() else None

    # The thing actually being predicted, in the units it is predicted in. Without
    # this the page is all monitoring machinery and never says what the model is
    # for. Written by run_openmeteo.py; absent for the live profile.
    recent, latest_actual, latest_actual_at = None, None, None
    pred_path = REPO_ROOT / "outputs" / f"predictions_{key}.csv"
    if pred_path.exists():
        preds = pd.read_csv(pred_path, parse_dates=["timestamp"])
        if not preds.empty:
            recent = {
                "timestamp": preds["timestamp"].dt.strftime("%Y-%m-%d %H:%M").tolist(),
                "actual": _floats(preds["actual"]),
                "predicted": _floats(preds["predicted"]),
            }
            latest_actual = round(float(preds["actual"].iloc[-1]), 1)
            # Dated, because a city's replay ends where its configured span ends,
            # not today. Kraków's last reading is six months old; a tile that
            # says "latest" invites a visitor to read a January number as now.
            # Built by hand rather than with strftime: "%-d" is POSIX-only and
            # "%#d" is Windows-only, and this runs on both.
            stamp = preds["timestamp"].iloc[-1]
            latest_actual_at = f"{stamp.day} {stamp:%b %Y}"

    retro = retrospective_block(key, runs)

    # The strongest baseline of all, and the one the table used to leave out. Its error on
    # each monitor window is already in the skill series, so the median is over the same
    # windows as every other row.
    if benchmark and retro:
        profile_rmse = [v for v in retro["skill"]["climatology_rmse"] if v is not None]
        benchmark["scored"].append({
            "name": "daily_profile",
            "detail": f"the mean of the last {retrospect.CLIMATOLOGY_DAYS} days for that hour of day",
            "median_rmse": float(pd.Series(profile_rmse).median()),
            "windows": len(profile_rmse), "uses_past_target": True,
        })

    # How long the model currently answering has been in service. The loop logs
    # which version served each run but never for how long, and that is where a
    # stale champion shows up first: a trigger that has gone quiet looks like a
    # healthy model until the age of the thing serving is on the page.
    champion_age_days, champion_version = None, None
    if "tags.champion_version" in runs:
        versions = runs["tags.champion_version"].tolist()
        champion_version = versions[-1]
        since = len(versions) - 1
        while since > 0 and versions[since - 1] == champion_version:
            since -= 1
        champion_age_days = int((runs["as_of"].iloc[-1] - runs["as_of"].iloc[since]).days)

    # What retraining was worth, from the retrospective rather than the benchmark
    # file: the benchmark comparison is unpaired, so where both distributions are
    # dominated by the same seasonal swing it mostly measures the season.
    # Johannesburg reads 0.0% that way while winning every window a retrained
    # model served.
    value = (retro or {}).get("retraining") or {}
    retrain_gain = round(value["across_replay"], 1) if "across_replay" in value else None
    # Scored on the weeks each model served, at 99% (docs/DECISIONS.md D7 and D8). The
    # figure on monitor windows stays in the payload for one job: the committed snapshots
    # were scored on it, and each is held to it before its section is drawn.
    retrain_acted = round(value["when_it_served"], 1) if "when_it_served" in value else None
    retrain_monitored = round(value["when_it_acted"], 1) if "when_it_acted" in value else None

    # The interval on each. Without it the page states Melbourne's +1.2% in the
    # same colour and typeface as Delhi's +49.4%, and only one of the two is
    # distinguishable from nothing.
    intervals = (retro or {}).get("retraining_ci") or {}
    acted_ci = intervals.get("when_it_served") or {}
    gain_ci = intervals.get("across_replay") or {}

    loc = profile.location
    return {
        "key": key,
        "retro": retro,
        "label": profile.label,
        "benchmark": benchmark,
        "target": {"name": "PM2.5", "units": "µg/m³", "who_24h_guideline": WHO_24H},
        "recent": recent,
        "story": _render_story(key, _story_facts(runs, retr, prom, benchmark, value, intervals)),
        "drift_date": drift_date,
        # Present only for profiles tied to a real place. The page plots one map
        # marker per profile that has one, so a location-less profile (the live
        # schedule, which reads the same Kraków source) simply gets no marker.
        "location": None if loc is None else {
            "name": loc.name,
            "country": loc.country,
            "lat": loc.latitude,
            "lon": loc.longitude,
        },
        "stats": {
            "runs": int(len(runs)),
            "retrains": int(len(retr)),
            "promotions": int(len(prom)),
            # Trained, judged, and thrown away: the gate's actual output.
            "rejected": int(len(retr) - len(prom)),
            "champion_age_days": champion_age_days,
            "champion_version": champion_version,
            "retrain_gain": retrain_gain,
            "retrain_gain_lo": round(gain_ci["lo"], 1) if gain_ci else None,
            "retrain_gain_hi": round(gain_ci["hi"], 1) if gain_ci else None,
            "retrain_gain_real": gain_ci.get("excludes_zero"),
            "retrain_acted": retrain_acted,
            "retrain_acted_lo": round(acted_ci["lo"], 1) if acted_ci else None,
            "retrain_acted_hi": round(acted_ci["hi"], 1) if acted_ci else None,
            # Whether the interval clears zero. The page colours and words the
            # tile off this rather than off the sign of the estimate, because
            # the sign of a number that could be nothing is not a finding.
            "retrain_acted_real": acted_ci.get("excludes_zero"),
            # How many independent observations those weeks are worth. Kraków's
            # 47 are worth about 5, and that single figure explains the width of
            # every interval on the page.
            "retrain_effective_n": acted_ci.get("n_effective"),
            "retrain_acted_windows": value.get("served_windows"),
            "retrain_win_rate": (round(value["served_win_rate"], 0)
                                 if "served_win_rate" in value else None),
            "retrain_monitored": retrain_monitored,
            "latest_skill": (
                round(retro["skill"]["champion"][-1], 3)
                if retro and retro["skill"]["champion"] and retro["skill"]["champion"][-1] is not None
                else None
            ),
            "latest_psi": round(float(latest["metrics.data_drift_psi"]), 2),
            "latest_r2": (round(float(latest["metrics.champion_r2"]), 2)
                          if "metrics.champion_r2" in latest else None),
            # In µg/m³, which is far more readable than R² for a headline number.
            "latest_rmse": (round(float(latest["metrics.champion_rmse"]), 1)
                            if "metrics.champion_rmse" in latest else None),
            "latest_actual": latest_actual,
            "latest_actual_at": latest_actual_at,
        },
        "as_of": _dates(runs["as_of"]),
        # The facts a reading quotes that differ from city to city: its dates, how
        # many runs, the first training window. Filled in the browser when a city
        # is picked, since one page serves all six.
        "guide": guides.city_context(
            profile.label, list(runs["as_of"]), cfg.monitor_days,
            (profile.replay.champion_train_start, profile.replay.champion_train_end)
            if profile.replay else None,
        ),
        "psi": {f: _floats(runs[f"metrics.psi_{f}"]) for f in DRIFT_FEATURES if f"metrics.psi_{f}" in runs},
        # Features whose PSI is identically zero for every run. That is not
        # stability: `psi()` bins on reference quantiles, so a feature that is
        # near-constant over the training window (precipitation in a dry city)
        # collapses to a single bin and returns 0.0 whatever the current window
        # does. Flagged so the chart can say "not measurable here" instead of
        # drawing a flat line that reads as "perfectly stable".
        "psi_degenerate": [
            f
            for f in DRIFT_FEATURES
            if f"metrics.psi_{f}" in runs and bool((runs[f"metrics.psi_{f}"] == 0).all())
        ],
        "perf_ratio": _floats(runs["metrics.perf_drift_ratio"]),
        "retrain": {"as_of": _dates(retr["as_of"]), "perf": _floats(retr["metrics.perf_drift_ratio"])},
        "holdout": {
            "as_of": _dates(judged["as_of"]),
            "champion": _floats(judged["metrics.champion_rmse_holdout"]) if not judged.empty else [],
            "challenger": _floats(judged["metrics.challenger_rmse"]) if not judged.empty else [],
        },
        "promoted": {
            "as_of": _dates(prom["as_of"]),
            "challenger": _floats(prom["metrics.challenger_rmse"]) if not prom.empty else [],
        },
        "coef": coef,
    }


def _slug(name: str) -> str:
    """'Kraków' -> 'krakow', 'Los Angeles' -> 'los_angeles' (ASCII, filename-safe)."""
    ascii_name = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    return "_".join(ascii_name.lower().split())


def publish_raw_data() -> list[dict]:
    """Copy each city's raw gathered observations into the published site.

    The chart data is a distilled summary; this makes the full hourly datasets the
    charts are built from downloadable too, so nothing we gather is thrown away.
    Reads the committed parquet caches directly (no network).
    """
    from driftloop.data.openmeteo import OpenMeteoSource  # noqa: E402

    OUT.mkdir(exist_ok=True)
    published = []
    for key in DISPLAY_ORDER:
        location = PROFILES[key].location
        if location is None:  # not a place -- nothing raw of its own to publish
            continue
        cache_path = OpenMeteoSource(location)._cache_path()
        if not cache_path.exists():
            print(f"  (no cached {location.name} data at {cache_path.name}; skipping)")
            continue
        df = pd.read_parquet(cache_path)
        filename = f"{_slug(location.name)}_hourly.csv"
        (OUT / filename).write_text(df.to_csv(index=False), encoding="utf-8")
        published.append({
            "city": location.name,
            "file": filename,
            "rows": int(len(df)),
            "start": pd.to_datetime(df["timestamp"]).min().strftime("%Y-%m-%d"),
            "end": pd.to_datetime(df["timestamp"]).max().strftime("%Y-%m-%d"),
        })
    return published


def sweep_block() -> dict | None:
    """Each alarm against each cause of drift, from scripts/sweep_knobs.py.

    The six cities show the loop acting; they cannot show that it acts *for the
    right reason*, because nobody knows the cause there. The simulated city has two
    dials that move the weather and the relationship separately, so each alarm can
    be checked against the cause it is supposed to answer to and the one it should
    ignore.

    The curves are relative to the reading with the dial at zero, and how often each
    alarm fires is published beside them: the season alone puts the weather index far
    past its alarm level, which the relative curve cannot show.
    """
    path = REPO_ROOT / "outputs" / "sweep.csv"
    if not path.exists():
        raise SystemExit("outputs/sweep.csv is missing: run scripts/sweep_knobs.py")
    df = pd.read_csv(path)

    out: dict[str, dict] = {}
    for knob in ("feature_shift", "drift_strength"):
        rows = df[df["sweep"] == knob].sort_values("level")
        if rows.empty:
            continue
        out[knob] = {
            "years": int(rows["years"].iloc[0]),
            **{name: _floats(rows[name]) for name in (
                "level", "max_psi", "perf_drift_ratio",
                "psi_rel", "psi_rel_lo", "psi_rel_hi", "perf_rel", "perf_rel_lo", "perf_rel_hi",
                "psi_fires", "ratio_fires", "skill_fires")},
        }
    return out or None


ABLATION_LABEL = {
    "ridge": "Ridge, as shipped",
    "ridge_tuned": "Ridge, tuned",
    "gbm_tuned": "Gradient boosting, tuned",
}


def _rebaseline_premiums(arm: str) -> dict[str, float]:
    """Each city's premium under one arm of the committed re-baseline."""
    path = REPO_ROOT / "outputs" / "rebaseline.csv"
    if not path.exists():
        return {}
    rows = pd.read_csv(path)
    rows = rows[rows["arm"] == arm]
    return dict(zip(rows["city"], rows["premium"].astype(float), strict=True))


def rebaseline_check(profiles: list[dict]) -> list[dict]:
    """Does this build still measure what the committed re-baseline says the loop does?

    `outputs/rebaseline.csv` is what the docs quote for the old loop against the
    new, and it is a snapshot. Its `fixed` arm is the configuration every profile
    now ships, so the premium this build just measured for a city has to match
    it; where it does not, the loop has moved and the snapshot wants re-running.
    """
    fixed = _rebaseline_premiums("fixed")
    out = []
    for p in profiles:
        live = (p.get("stats") or {}).get("retrain_monitored")
        snap = fixed.get(p["label"])
        if live is None or snap is None:
            continue
        out.append({
            "city": p["label"],
            "rebaseline": round(snap, 1),
            "page": round(float(live), 1),
            "passed": abs(round(snap, 1) - round(float(live), 1)) <= 0.1,
        })
    return out


def ablation_block(profiles: list[dict]) -> dict | None:
    """The model-class ablation, from scripts/ablate_model.py.

    The hardest test on this page's headline. Every published number came from a
    Ridge whose penalty is close to inert, so "retraining pays" was compatible
    with a duller reading: a linear model misspecifies seasonal structure and
    refitting papers over it. Two cities replayed under three model settings
    separate the two.

    Published with both of the script's validity checks attached rather than only
    the result, because the checks are what license reading it at all. The
    experiment compares model *classes* only if the tuned tree is genuinely the
    better model over the replay; where it is not, the arms are two misspecified
    models and the comparison says nothing about linearity. And the untouched
    Ridge arm has to reproduce the figures the rest of the site publishes, or the
    replay harness is not faithful and none of the arms mean anything.

    Both are derived here from the same numbers the chart draws, rather than
    written down, so the page cannot claim a check passed while showing the
    arithmetic that says it did not.

    The faithfulness check matters more here than it does in the script that
    produces the CSV. This replay is expensive and does not change week to week,
    so ``outputs/model_ablation*`` is committed and the weekly rebuild reads the
    snapshot rather than re-running it. A snapshot goes stale silently: change a
    loop threshold and every other number on the page moves while these do not.
    Comparing the untouched arm against the premium this build just computed for
    the same city is what turns that into a visible failure.
    """
    path = REPO_ROOT / "outputs" / "model_ablation.csv"
    series_path = REPO_ROOT / "outputs" / "model_ablation_series.json"
    if not path.exists():
        return None
    df = pd.read_csv(path)
    if df.empty:
        return None

    # The paired result: how many points of premium the flexible model absorbs,
    # over the weeks both arms retrained. Positive means retraining is worth less
    # to a model that can bend, which is what the confound predicts.
    paired = {}
    if series_path.exists():
        series = json.loads(series_path.read_text(encoding="utf-8"))
        for row in series.get("comparisons", []):
            if "ridge_minus_gbm" not in row:
                continue
            paired[row["city"]] = {
                "points": row["ridge_minus_gbm"],
                "lo": row["ridge_minus_gbm_lo"],
                "hi": row["ridge_minus_gbm_hi"],
                "real": bool(row["ridge_minus_gbm_real"]),
                "weeks": row["shared_weeks"],
            }

    # What this build measured for the same cities, to check the snapshot
    # against. The ablation was re-run on the loop as it ships on 2026-11-10, so
    # its untouched arm is that loop and has to reproduce this page. Rounded to
    # one decimal because that is the precision the rest of the page publishes.
    published = {
        p["label"]: (p.get("stats") or {}).get("retrain_monitored")
        for p in profiles
    }

    cities = []
    for city, rows in df.groupby("city", sort=False):
        by_kind = {r["kind"]: r for _, r in rows.iterrows()}
        if not {"ridge", "ridge_tuned", "gbm_tuned"} <= set(by_kind):
            continue
        # Check one: the tree has to be the better model over the replay, or it
        # absorbed nothing and both arms are misspecified. Margin published, not
        # just the verdict -- it is 0.20 µg/m³ in Delhi and 0.02 in Los Angeles,
        # and a check that passes by 0.02 should look like one on the page.
        margin = float(by_kind["ridge_tuned"]["median_rmse"] - by_kind["gbm_tuned"]["median_rmse"])
        # Check two: the untouched arm still reproduces what this build just
        # published for the same city, or the snapshot has gone stale.
        shipped = round(float(by_kind["ridge"]["premium"]), 1)
        live = published.get(city)
        faithful = None if live is None else {
            "arm": shipped,
            "published": round(float(live), 1),
            "passed": abs(shipped - round(float(live), 1)) <= 0.1,
        }
        cities.append({
            "city": city,
            "paired": paired.get(city),
            "tree_is_better": {"margin": round(margin, 2), "passed": margin > 0},
            "reproduces_published": faithful,
            "arms": [
                {
                    "kind": kind,
                    "label": ABLATION_LABEL.get(kind, kind),
                    "premium": float(r["premium"]),
                    "lo": float(r["premium_lo"]),
                    "hi": float(r["premium_hi"]),
                    "real": bool(r["premium_real"]),
                    "median_rmse": float(r["median_rmse"]),
                    "cv_rmse": float(r["cv_rmse"]),
                    "promotions": int(r["promotions"]),
                }
                for kind, r in by_kind.items()
            ],
        })
    return {"cities": cities} if cities else None


CALENDAR_PAIRS = {
    "refit_vs_shipped": ("weekly_refit", "shipped"),
    "exam_vs_refit": ("weekly_exam", "weekly_refit"),
    "exam_vs_shipped": ("weekly_exam", "shipped"),
}


def calendar_block(profiles: list[dict]) -> dict | None:
    """The loop against retraining on a calendar, from scripts/calendar_baseline.py.

    Every other result on the page compares the loop with its first model never
    retrained. That shows retraining is worth something, not that the loop's
    alarms and exam are. Two calendars separate the two: a challenger every week
    that sits the usual exam, and one shipped with no exam at all.

    Fifteen cities, the six this page shows and nine it does not. Each city's
    reading and the verdicts across cities are the script's, under the rule its
    registration fixed before any arm ran, so they are copied here rather than
    recomputed.

    A committed snapshot, like the ablation, and checked the same way: the
    shipped arm in each of the six has to reproduce the premium this build just
    measured for that city, or the page draws nothing and says why.
    """
    root = REPO_ROOT / "outputs" / "calendar"
    arms_path, comps_path, scores_path = (
        root / "arms.csv", root / "comparisons.csv", root / "scores.json")
    if not (arms_path.exists() and comps_path.exists() and scores_path.exists()):
        return None
    arms = pd.read_csv(arms_path)
    comps = pd.read_csv(comps_path)
    scores = json.loads(scores_path.read_text(encoding="utf-8"))

    published = {p["label"]: (p.get("stats") or {}).get("retrain_monitored") for p in profiles}
    stale = []
    for _, row in arms[(arms["arm"] == "shipped") & (arms["group"] == "six")].iterrows():
        live = published.get(row["city"])
        if live is None:
            continue
        snapshot, page = round(float(row["premium"]), 1), round(float(live), 1)
        if abs(snapshot - page) > 0.1:
            stale.append({"city": row["city"], "snapshot": snapshot, "published": page})

    def _comparison(city: str, x: str, y: str) -> dict | None:
        rows = comps[(comps["city"] == city) & (comps["x"] == x) & (comps["y"] == y)]
        if rows.empty:
            return None
        row = rows.iloc[0]
        # The same comparison over every week, ties included: reported beside the
        # registered figure, not scored.
        all_weeks = {"value": float(row["all_weeks"]), "lo": float(row["all_weeks_lo"]),
                     "hi": float(row["all_weeks_hi"]), "weeks": int(row["weeks"])}
        # Fewer differing weeks than the registered minimum carries no interval.
        if pd.isna(row["acted"]):
            return {"value": None, "lo": None, "hi": None, "reading": row["reading"],
                    "differing": int(row["differing"]), "all_weeks": all_weeks}
        return {
            "value": float(row["acted"]), "lo": float(row["acted_lo"]),
            "hi": float(row["acted_hi"]), "reading": row["reading"],
            "differing": int(row["differing"]), "all_weeks": all_weeks,
        }

    cities = []
    for (group, city), rows in arms.groupby(["group", "city"], sort=False):
        by_arm = {r["arm"]: r for _, r in rows.iterrows()}
        cities.append({
            "city": city,
            "group": group,
            "runs": int(by_arm["shipped"]["runs"]),
            "trained": {arm: int(r["retrains"]) for arm, r in by_arm.items()},
            "promoted": {arm: int(r["promotions"]) for arm, r in by_arm.items()},
            **{key: _comparison(city, x, y) for key, (x, y) in CALENDAR_PAIRS.items()},
        })
    verdicts = {
        key: scores["verdicts"][f"{x}_vs_{y}"] for key, (x, y) in CALENDAR_PAIRS.items()
    }
    return {
        "cities": cities,
        "verdicts": verdicts,
        "void": bool(scores["void"]),
        "stale": stale,
    }


def split_block(profiles: list[dict]) -> dict | None:
    """Why each week's forecast was wrong, from scripts/split_error.py.

    Each week's error is split three ways: what a same-day weather forecast
    would have removed, what a model refitted through the week would have
    removed (the relation moving), and what neither removes. Fifteen cities
    across the page, and week by week for the six it shows. The registration
    allowed the weekly display once its third prediction held: the relation part
    ranks the cities as retraining's gain does.

    The counts, verdicts and intervals are the script's, copied rather than
    recomputed. Only the weekly parts are derived here, by ``driftloop.split``
    with the registered formula. A committed snapshot, checked like the calendar
    test: each of the six's replay has to reproduce the premium this build just
    measured for it, or the page draws nothing and says why.
    """
    root = REPO_ROOT / "outputs" / "split"
    tables = split.load(root)
    scores_path, described_path = root / "scores.json", root / "described.json"
    if tables is None or not (scores_path.exists() and described_path.exists()):
        return None
    weeks, cities = tables
    scores = json.loads(scores_path.read_text(encoding="utf-8"))
    described = json.loads(described_path.read_text(encoding="utf-8"))

    published = {p["label"]: (p.get("stats") or {}).get("retrain_monitored") for p in profiles}
    stale = []
    for _, row in cities[cities["group"] == "six"].iterrows():
        live = published.get(row["city"])
        if live is None:
            continue
        snapshot, page = round(float(row["replay_premium"]), 1), round(float(live), 1)
        if abs(snapshot - page) > 0.1:
            stale.append({"city": row["city"], "snapshot": snapshot, "published": page})

    def _share(row, part: str) -> dict:
        return {key: round(100 * float(row[f"{part}{suffix}"]), 2)
                for key, suffix in (("value", ""), ("lo", "_lo"), ("hi", "_hi"))}

    per_city = [{
        "city": row["city"],
        "group": row["group"],
        "premium": round(float(row["premium"]), 2),
        "weeks": int(row["weeks"]),
        "largest": row["largest"],
        "reach": round(100 * float(row["reach"]), 1),
        "retrain_weeks": int(row["retrain_weeks"]),
        "retrain_weeks_relation": int(row["retrain_weeks_relation"]),
        **{part: _share(row, part) for part in split.PARTS},
    } for _, row in cities.iterrows()]

    by_week = {}
    for profile in profiles:
        rows = split.city_weeks(weeks, profile["label"])
        if rows.empty:
            continue
        by_week[profile["label"]] = {
            "week_end": _dates(rows["week_end"]),
            "retrained": [bool(v) for v in rows["retrained"]],
            "largest": list(rows["largest"]),
            **{col: [round(float(v), 2) for v in rows[col]] for col in (*split.PARTS, "error")},
        }

    p1, p2, p3, p4 = (scores[k] for k in ("P1", "P2", "P3", "P4"))
    return {
        "cities": per_city,
        "weeks": by_week,
        "void": bool(scores["void"]),
        "stale": stale,
        "entering": scores["entering"],
        "two_thirds": scores["two_thirds"],
        "verdicts": {
            "unexplained_largest": {"count": p1["unexplained_largest"], "verdict": p1["verdict"]},
            "relation_smallest": {"count": p2["relation_smallest"], "verdict": p2["verdict"]},
            "ranks_premium": {"rho": round(p3["rho"], 3), "p": round(p3["p"], 4),
                              "verdict": p3["verdict"]},
            "retrains_not_relation": {
                "weeks": p4["retrain_weeks"], "relation": p4["relation_largest"],
                "share": round(100 * p4["share"], 1),
                "by_city": [round(100 * v, 1) for v in p4["city_bootstrap"]],
                "verdict": p4["verdict"],
            },
        },
        # Reported beside the verdicts and deciding nothing.
        "means": {part: {k: round(100 * described["means"][part][k], 1)
                         for k in ("point", "lo", "hi")} for part in split.PARTS},
        "reach_median": round(100 * described["reach"]["median"], 1),
        "other_weeks_relation": round(100 * described["other_weeks"]["share"], 1),
    }


# Every registered test, oldest first: its file, what it asked, how many of its predictions
# held out of how many, and the answer. The outcomes are fixed: each is scored in
# docs/evaluation.md, and a registration is never scored twice. ``None`` is not scored yet.
# A test holds this list to the files in docs/registrations.
REGISTERED = (
    ("2026-11-10-fixes-on-the-loop-as-shipped", "Do five changes to the alarms and the exam "
     "improve the forecasts?", 7, 10, "None does in two cities, the bar set in advance."),
    ("2026-11-10-second-alarm-on-held-out-cities", "Does the second alarm work in nine cities the "
     "loop was not built on?", 3, 4, "It shortens the silences. Accuracy moves both ways."),
    ("2026-11-11-premium-on-held-out-cities", "Does a city's seasonal swing say where retraining "
     "pays?", 1, 2, "No: it sorted 3 of the 9 cities right."),
    ("2026-11-15-calendar-retraining-baseline", "Do the alarms and the exam beat retraining on a "
     "calendar?", 3, 4, "No: retraining every week with no exam was better in 3 of 15 cities, "
     "worse in none."),
    ("2026-11-23-why-a-forecast-was-wrong", "Why was a forecast wrong?", 3, 4,
     "Mostly for reasons no retrain can reach."),
    ("2026-12-27-full-year-model", "Does a model that has seen every season still need "
     "retraining?", None, 3, "Not scored yet: its test weeks end in February 2027."),
)


def analysis_block(profiles: list[dict]) -> dict | None:
    """How the results were obtained, and the comparison with a forecast that needs no model.

    Read from the committed outputs of scripts/correction.py, season_check.py and
    service_lag.py. They are snapshots like the calendar test, so each city's published
    premium is held to the one this build measured, and ``stale`` says where it differs.
    """
    folder = REPO_ROOT / "outputs" / "correction"
    paths = [folder / name for name in ("summary.json", "weeks.csv", "season.json", "service_lag.json")]
    if not all(path.exists() for path in paths):
        return None
    summary, season, lag = (json.loads(paths[i].read_text(encoding="utf-8")) for i in (0, 2, 3))
    weeks = pd.read_csv(paths[1])
    measured = {p["label"]: p["stats"]["retrain_acted"] for p in profiles}

    rivals, won, compared = [], 0, 0
    for city, rows in weeks.groupby("city", sort=False):
        # From the second week, as scripts/correction.py compares every pair.
        loop, profile = (np.sqrt(rows[k].to_numpy()[1:]) for k in ("served", "profile"))
        found = stats.block_bootstrap(
            (loop, profile), stats.pct_improvement_paired, alpha=stats.HEADLINE_ALPHA)
        won += int((loop < profile).sum())
        compared += len(loop)
        rivals.append({
            "city": city, "group": summary["cities"][city]["group"],
            "loop_vs_profile": {
                "value": round(found.point, 2), "lo": round(found.lo, 2), "hi": round(found.hi, 2),
                "weeks": found.n,
                "reading": "better" if found.lo > 0 else "worse" if found.hi < 0 else "not shown",
            },
            "rmse": {k: round(summary["cities"][city]["rmse"][k], 1)
                     for k in ("served", "frozen", "refit", "profile")},
        })

    data = []
    for p in profiles:
        plan = PROFILES[p["key"]].replay
        source = OpenMeteoSource(PROFILES[p["key"]].location)
        first = source.get_data(plan.champion_train_start, plan.champion_train_end)
        # Up to the last run and no further: what the replay never read is not described.
        whole = source.get_data(plan.champion_train_start, plan.last_run)
        data.append({
            "city": p["label"],
            "train_start": f"{plan.champion_train_start:%Y-%m-%d}",
            "train_end": f"{plan.champion_train_end:%Y-%m-%d}",
            "train_weeks": round((plan.champion_train_end - plan.champion_train_start).days / 7, 1),
            "train_hours": len(first),
            **describe(whole, plan.champion_train_end, WHO_24H),
            "runs": p["stats"]["runs"], "first_run": p["as_of"][0], "last_run": p["as_of"][-1],
            "weeks_served": p["stats"]["retrain_acted_windows"],
            "independent": round(p["stats"]["retrain_effective_n"], 1),
        })

    moved = {c: row["published"]["point"] - row["one_week_later"]["point"] for c, row in lag.items()}
    exam = summary["exam"]["six"]["short"]
    return {
        "data": data,
        "rivals": rivals,
        "rival_weeks": {"won": won, "compared": compared},
        "profile_lower": summary["lower_rmse_than_loop"]["profile"],
        "season": {
            **{k: season["reading"][k] for k in ("cities", "season", "premise")},
            "weeks": {part: next(iter(season["cities"].values()))[part]["weeks"]
                      for part in ("away", "returned")},
            "by_city": [{"city": city, **{
                part: {"old": round(row[part]["last_year"], 1), "refit": round(row[part]["refit"], 1),
                       "gain": round(row[part]["refit_lower_pct"], 1)}
                for part in ("away", "returned")}} for city, row in season["cities"].items()],
        },
        "exam": {"n": exam["n"], "harmful": exam["harmful"]},
        "intervals": {name: {k: summary["false_alarms"][name][k] for k in ("median_pct", "max_pct")}
                      for name in ("published", "level_99")},
        "fits": summary["fits"], "seconds": summary["seconds"],
        "lag": {"largest": round(max(moved.values()), 1), "reading_changed": sum(
            (row["published"]["lo"] > 0) != (row["one_week_later"]["lo"] > 0) for row in lag.values())},
        "registered": [
            {"file": f"docs/registrations/{name}.md", "date": name[:10], "question": question,
             "held": held, "of": of, "answer": answer}
            for name, question, held, of, answer in REGISTERED
        ],
        "stale": [
            {"city": c, "snapshot": round(summary["cities"][c]["premium"]["point"], 1), "published": v}
            for c, v in measured.items()
            if abs(summary["cities"][c]["premium"]["point"] - v) > 0.1
        ],
    }


def guides_block() -> dict[str, dict]:
    """How to read each chart, filled in with the thresholds the loop is running.

    The prose lives in ``driftloop.guides`` because the Streamlit app draws the
    same quantities and imports the same module. Two copies of a reading is two
    readings within a month, which is the failure the shared stylesheet and the
    single ``retrospect`` implementation already exist to avoid.

    The thresholds are filled here, once, against the config that produced
    these charts. The facts that differ by city (dates, run counts) stay as
    tokens and are filled in the browser from each profile's ``guide`` entry.
    """
    from driftloop.drift import PSI_SIGNIFICANT, PSI_STABLE  # noqa: E402

    cfg = PROFILES[DISPLAY_ORDER[0]].loop
    located = [PROFILES[k].location for k in DISPLAY_ORDER if PROFILES[k].location]
    leads = {loc.forecast_lead_days for loc in located}
    return guides.payload(guides.context(
        cfg,
        horizon_days=leads.pop() if len(leads) == 1 else None,
        climatology_days=retrospect.CLIMATOLOGY_DAYS,
        psi_bands={"stable": PSI_STABLE, "significant": PSI_SIGNIFICANT},
        span=guides.replay_span(PROFILES[k] for k in DISPLAY_ORDER),
    ))


def schedule_block() -> dict | None:
    """How the unattended loop is doing, as a few facts rather than as charts.

    Reports what the tracking store contains and nothing about what produced it.
    A cycle logged by hand and a cycle logged by the weekly Action are
    indistinguishable here, so the page states the count and the dates and makes
    no claim about the cron.
    """
    profile = PROFILES[SCHEDULE_KEY]
    runs = load_runs(profile.db_filename, profile.loop.experiment_name)
    if runs.empty:
        return None
    logged = heartbeat.check(pd.to_datetime(runs["start_time"]).max()).last_logged
    return {
        "cycles": int(len(runs)),
        "first": runs["as_of"].min().strftime("%Y-%m-%d"),
        "last": runs["as_of"].max().strftime("%Y-%m-%d"),
        "logged_at": logged.strftime("%Y-%m-%d"),
        # The heartbeat, for the page to age in the reader's browser rather than
        # at build time: a page that stopped being rebuilt has to show the gap
        # growing, which a "days since" baked in here never would. The limit is
        # the one the weekly job fails on, read from the code, not retyped.
        "logged_at_utc": logged.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "max_silence_days": heartbeat.MAX_SILENCE_DAYS,
        # Once the weekly run is switched off, its silence is the decision and
        # the page says so instead of aging the heartbeat.
        "switched_off": heartbeat.SWITCHED_OFF,
        "champion_version": (
            runs["tags.champion_version"].iloc[-1] if "tags.champion_version" in runs else None
        ),
        "retrains": int((runs["tags.retrain_triggered"] == "True").sum()),
        # Monitor cycles only, so the bootstrap that registered v1 is not counted.
        "promotions": int((runs["tags.promotion_decision"] == "promoted").sum()),
    }


def method_block() -> dict:
    """The page's "how this works" section, read out of the code that runs.

    Every number here is introspected rather than retyped, so the published
    description of the method cannot quietly drift away from the method. If
    someone changes the retrain threshold, the page changes with it.
    """
    from driftloop.config import TARGET  # noqa: E402
    from driftloop.drift import PSI_SIGNIFICANT, PSI_STABLE  # noqa: E402
    from driftloop.model import build_pipeline, train  # noqa: E402

    pipeline = build_pipeline()

    def _thresholds(cfg) -> dict:
        return {
            "monitor_days": cfg.monitor_days,
            "challenger_train_days": cfg.challenger_train_days,
            "holdout_days": cfg.holdout_days,
            "perf_drift_threshold": cfg.perf_drift_threshold,
            "psi_threshold": cfg.psi_threshold,
            "promotion_margin": cfg.promotion_margin,
            "skill_floor": cfg.skill_floor,
        }

    located = [PROFILES[k].location for k in DISPLAY_ORDER if PROFILES[k].location]
    leads = {loc.forecast_lead_days for loc in located}
    # None when the cities disagree, which the page renders as "mixed" rather
    # than picking one and quietly misdescribing the others.
    horizon_days = leads.pop() if len(leads) == 1 else None

    shown = [PROFILES[k].loop for k in DISPLAY_ORDER]
    params = _thresholds(shown[0])
    # The page says these thresholds are the same for every city -- which is what
    # makes the cities comparable at all. Check it rather than assert it, so
    # tuning one city later can't leave the claim stranded.
    uniform = all(_thresholds(cfg) == params for cfg in shown)

    return {
        "estimator": " → ".join(type(step).__name__ for _, step in pipeline.steps),
        "alpha": float(pipeline.named_steps["ridge"].alpha),
        # Where the loop picks the penalty at each fit there is no one value to print.
        "alpha_tuned": bool(shown[0].tune_alpha),
        "features": list(FEATURES),
        # The subset PSI is computed over, and the subset the charts colour.
        # Split out so the page cannot invent a drift series for a feature the
        # loop never measured drift on.
        "drift_features": list(DRIFT_FEATURES),
        "target": TARGET,
        # Features and the target share one timestamp in the column contract, so
        # the horizon lives entirely in *which* weather the source fetches: at a
        # lead of N days the features are the forecast issued N days before the
        # target hour. Read off the configs rather than retyped, for the same
        # reason as the thresholds below.
        "horizon_days": horizon_days,
        "val_fraction": float(inspect.signature(train).parameters["val_fraction"].default),
        "params": params,
        "params_uniform": uniform,
        "psi_bands": {"stable": PSI_STABLE, "significant": PSI_SIGNIFICANT},
        # Where a promotion stops counting as short-serving on the gate chart.
        # Published rather than repeated in the JavaScript, because the Streamlit
        # app draws the same split and two hand-kept copies of one threshold is
        # how the two UIs end up telling different stories.
        "gate_long_weeks": retrospect.GATE_LONG_WEEKS,
    }


def build() -> Path:
    # Only the sources in DISPLAY_ORDER are published (synthetic is excluded).
    profiles = [d for d in (profile_data(k) for k in DISPLAY_ORDER) if d is not None]
    if not profiles:
        raise SystemExit("No profiles have data. Run the pipelines first.")

    OUT.mkdir(exist_ok=True)
    payload = {
        "built": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M"),
        "raw_data": publish_raw_data(),
        "method": method_block(),
        "sweep": sweep_block(),
        "guides": guides_block(),
        # The same city facts for a page that draws every city at once.
        "guide_all": guides.all_cities_context(
            guides.replay_span(PROFILES[k] for k in DISPLAY_ORDER),
            PROFILES[DISPLAY_ORDER[0]].loop.monitor_days,
            (min(len(p["as_of"]) for p in profiles), max(len(p["as_of"]) for p in profiles)),
        ),
        "ablation": ablation_block(profiles),
        "calendar": calendar_block(profiles),
        "split": split_block(profiles),
        "analysis": analysis_block(profiles),
        "rebaseline_check": rebaseline_check(profiles),
        "schedule": schedule_block(),
        "profiles": profiles,
    }
    out = OUT / "data.json"
    out.write_text(json.dumps(payload, indent=None), encoding="utf-8")
    print(f"wrote {out}  ({out.stat().st_size // 1024} KB, "
          f"{len(profiles)} profiles: {', '.join(p['key'] for p in profiles)})")
    return out


if __name__ == "__main__":
    build()
