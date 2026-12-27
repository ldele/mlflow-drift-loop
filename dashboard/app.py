"""Drift-loop dashboard: the operator's view of one city's MLflow backend.

Reads the backend directly, so it shows whatever the last run left in it.
Per-run detail (feature distributions, champion predictions) comes from the
artifacts each run logs rather than from the data source, so the detail panels
work the same against synthetic and real data.

    streamlit run dashboard/app.py
"""

from __future__ import annotations

import inspect
import json
import os
import subprocess
import sys
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import streamlit as st
from mlflow.tracking import MlflowClient

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import theme  # noqa: E402
from driftloop import tracking  # noqa: E402
from driftloop.config import (  # noqa: E402
    CITY_CLI_NAMES,
    DRIFT_FEATURES,
    FEATURES,
    PROFILES,
    TARGET,
)
from driftloop import guides  # noqa: E402
from driftloop.drift import PSI_SIGNIFICANT, PSI_STABLE  # noqa: E402
from driftloop.model import build_pipeline, train as train_model  # noqa: E402
from driftloop import retrospect  # noqa: E402
from driftloop import split as error_split  # noqa: E402

st.set_page_config(page_title="Drift loop", page_icon="~", layout="wide")

# What each city's replay is about. Keyed by profile so a city without an entry
# falls back to the generic line rather than borrowing another city's, which
# would describe the wrong season on the wrong page.
CITY_STORY = {
    "openmeteo": " Kraków: a model trained on summer air meets the winter heating season in a "
    "valley that traps smog.",
    "openmeteo_delhi": " Delhi: a model trained in the monsoon meets the burning season, which "
    "triples PM2.5.",
    "openmeteo_la": " Los Angeles is the control: little seasonal change, so little for the "
    "loop to catch.",
    "openmeteo_santiago": " Santiago is Kraków's twin half a year out of step: the same trapped "
    "winter air, with winter in June.",
    "openmeteo_joburg": " Johannesburg is where the promotion exam turns most rivals away.",
    "openmeteo_melbourne": " Melbourne stays near the WHO guideline all year and its model "
    "still decays.",
}


# --------------------------------------------------------------------------- #
# Data access (keyed by profile so the cache is per-backend)                  #
# --------------------------------------------------------------------------- #
@st.cache_data(ttl=10)
def load_runs(db_filename: str, experiment: str) -> pd.DataFrame:
    tracking.setup(experiment, db_filename)
    df = mlflow.search_runs(experiment_names=[experiment], order_by=["attributes.start_time ASC"])
    if df.empty or "tags.cycle_type" not in df:
        return pd.DataFrame()
    df = df[df["tags.cycle_type"] == "monitor"].copy()
    if df.empty:
        return df
    df["as_of"] = pd.to_datetime(df["params.as_of"])
    return df.sort_values("as_of").reset_index(drop=True)


@st.cache_data(ttl=10)
def load_versions(db_filename: str, experiment: str, model: str) -> pd.DataFrame:
    tracking.setup(experiment, db_filename)
    client = MlflowClient()
    try:
        versions = client.search_model_versions(f"name='{model}'")
        # search_model_versions doesn't reliably populate aliases; read the
        # authoritative alias -> version map off the registered model itself.
        alias_map = client.get_registered_model(model).aliases or {}
    except Exception:
        return pd.DataFrame()

    version_alias: dict[str, list[str]] = {}
    for alias, ver in alias_map.items():
        version_alias.setdefault(str(ver), []).append(alias)

    rows = []
    for mv in versions:
        row = {
            "version": int(mv.version),
            "alias": ", ".join(version_alias.get(str(mv.version), [])),
            "train_start": pd.to_datetime(mv.tags.get("train_start")),
            "train_end": pd.to_datetime(mv.tags.get("train_end")),
            "baseline_rmse": float(mv.tags.get("baseline_rmse", "nan")),
            "n_rows": int(mv.tags.get("n_rows", 0)),
        }
        for name in [*FEATURES, "intercept"]:
            row[f"coef_{name}"] = float(mv.tags.get(f"coef_{name}", "nan"))
        rows.append(row)
    return pd.DataFrame(rows).sort_values("version").reset_index(drop=True)


@st.cache_data(ttl=60)
def load_run_meta(meta_filename: str) -> dict:
    path = REPO_ROOT / "outputs" / meta_filename
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


@st.cache_data(ttl=60)
def load_calendar(city: str) -> dict | None:
    """One city's arms and comparisons from the calendar test, with the verdicts.

    Read from the committed ``outputs/calendar/`` written by
    ``scripts/calendar_baseline.py``. ``None`` where those files are not built or
    the city was not one of the fifteen.
    """
    root = REPO_ROOT / "outputs" / "calendar"
    arms_path, comps_path, scores_path = (
        root / "arms.csv", root / "comparisons.csv", root / "scores.json")
    if not (arms_path.exists() and comps_path.exists() and scores_path.exists()):
        return None
    arms = pd.read_csv(arms_path)
    comps = pd.read_csv(comps_path)
    arms, comps = arms[arms["city"] == city], comps[comps["city"] == city]
    if arms.empty:
        return None
    return {
        "arms": {r["arm"]: r.to_dict() for _, r in arms.iterrows()},
        "comparisons": {f"{r['x']}_vs_{r['y']}": r.to_dict() for _, r in comps.iterrows()},
        "verdicts": json.loads(scores_path.read_text(encoding="utf-8"))["verdicts"],
    }


@st.cache_data(ttl=60)
def load_split(city: str) -> dict | None:
    """One city's split of each week's error, from ``scripts/split_error.py``.

    Read from the committed ``outputs/split/``: the city's row of shares and
    intervals, and its weeks as ``driftloop.split.city_weeks`` draws them.
    ``None`` where those files are not built or the city was not one of the
    fifteen.
    """
    tables = error_split.load(REPO_ROOT / "outputs" / "split")
    if tables is None:
        return None
    weeks, cities = tables
    row = cities[cities["city"] == city]
    if row.empty:
        return None
    return {"city": row.iloc[0].to_dict(), "weeks": error_split.city_weeks(weeks, city)}


def _none(n: int) -> str:
    """A count in prose, where zero reads as "none"."""
    return "none" if n == 0 else str(n)


def _resolve_artifact(db_filename: str, run_id: str, rel: str) -> Path:
    """Locate a run artifact.

    Prefers MLflow's resolver and falls back to the local artifact tree when the
    stored URI is absolute for another machine, which is the case for a backend
    generated on the CI runner. The run_id is the on-disk directory name.
    """
    try:
        return Path(mlflow.artifacts.download_artifacts(run_id=run_id, artifact_path=rel))
    except Exception:
        local = tracking._artifact_dir(db_filename) / run_id / "artifacts" / rel
        if local.exists():
            return local
        raise


@st.cache_data(ttl=30)
def load_monitoring(db_filename: str, experiment: str, run_id: str) -> tuple[pd.DataFrame, dict]:
    """Per-run predictions CSV + feature-distribution JSON, resilient to
    cross-machine absolute artifact paths."""
    tracking.setup(experiment, db_filename)
    preds = pd.read_csv(
        _resolve_artifact(db_filename, run_id, "monitoring/monitor_predictions.csv"),
        parse_dates=["timestamp"],
    )
    report = json.loads(
        _resolve_artifact(db_filename, run_id, "monitoring/feature_distributions.json").read_text(
            encoding="utf-8"
        )
    )
    return preds, report


@st.cache_data(ttl=30)
def load_retrospective(db_filename: str, experiment: str, profile_key: str):
    """Every registered version scored on every monitoring window.

    Needs to re-read old windows, so it exists only for the profiles whose data
    is a fixed cached span (see ``replayable_source``). Returns None elsewhere
    and the panels that depend on it say so rather than half-rendering.
    """
    from driftloop.data import replayable_source

    profile = PROFILES[profile_key]
    source = replayable_source(profile)
    if source is None:
        return None
    cfg = profile.loop
    tracking.setup(experiment, db_filename)
    runs = load_runs(db_filename, experiment)
    if runs.empty or "tags.champion_version" not in runs:
        return None
    models = retrospect.registered_models(MlflowClient(), cfg.registered_model_name)
    if not models:
        return None
    frame = runs.copy()
    frame["champion_version"] = runs["tags.champion_version"].astype(int)
    return retrospect.build(
        source, frame, models, cfg.monitor_days,
        profile.location.forecast_lead_days, cfg.promotion_margin,
    )


@st.cache_data(ttl=30)
def load_training_band(db_filename: str, experiment: str, profile_key: str):
    """The range each feature held while the first champion was trained.

    Drawn behind the feature series: the band is what the model was shown, the
    line is what the world did afterwards, and a line leaving its band is the
    case for retraining before any statistic is computed. Measured over the same
    window length the line averages over, or the two sides are not comparable.
    """
    from driftloop.data import replayable_source

    profile = PROFILES[profile_key]
    source = replayable_source(profile)
    if source is None:
        return None
    tracking.setup(experiment, db_filename)
    models = retrospect.registered_models(MlflowClient(), profile.loop.registered_model_name)
    if not models:
        return None
    bootstrap = models[min(models)]  # the version everything else drifted away from
    return (
        retrospect.training_window_stats(source, bootstrap, profile.loop.monitor_days),
        bootstrap.train_start,
        bootstrap.train_end,
    )


@st.cache_data(ttl=30)
def load_importance(db_filename: str, experiment: str, profile_key: str, version: int, as_of: str):
    """How far the prediction moves per 1-sd move in each feature, in µg/m³.

    The comparable version of the coefficient panels. A slope per hPa and one per
    W/m² answer different questions, so the largest raw coefficient is usually
    just the feature with the smallest units; scaling by each feature's own
    spread over a real window puts them all in µg/m³.
    """
    from driftloop.data import replayable_source

    profile = PROFILES[profile_key]
    source = replayable_source(profile)
    if source is None:
        return None
    tracking.setup(experiment, db_filename)
    models = retrospect.registered_models(MlflowClient(), profile.loop.registered_model_name)
    model = models.get(int(version))
    if model is None:
        return None
    # Taken as a string so the cache key is a plain scalar rather than a
    # Timestamp Streamlit has to reach for pickle to hash.
    end = pd.Timestamp(as_of)
    window = source.get_data(end - pd.Timedelta(profile.loop.monitor_days, unit="D"), end)
    if window.empty:
        return None
    ranked = model.importance(window)
    # The two clock terms are folded into one entry: separately they are half a
    # daily cycle each and neither number means anything on its own.
    rows = [(f, v) for f, v in ranked.items() if f in DRIFT_FEATURES]
    rows.append(("hour of day", sum(v for f, v in ranked.items() if f not in DRIFT_FEATURES)))
    rows.sort(key=lambda kv: kv[1], reverse=True)
    return [f for f, _ in rows], [round(v, 3) for _, v in rows]


def champion_age_days(runs: pd.DataFrame) -> tuple[int | None, str | None]:
    """How long the version currently serving has been the one serving."""
    if "tags.champion_version" not in runs or runs.empty:
        return None, None
    versions = runs["tags.champion_version"].tolist()
    current = versions[-1]
    since = len(versions) - 1
    while since > 0 and versions[since - 1] == current:
        since -= 1
    return int((runs["as_of"].iloc[-1] - runs["as_of"].iloc[since]).days), current


def psi_status(value: float) -> tuple[str, str]:
    if value > PSI_SIGNIFICANT:
        return "significant", theme.CRITICAL
    if value > PSI_STABLE:
        return "moderate", theme.WARNING
    return "stable", theme.GOOD


# --------------------------------------------------------------------------- #
# Profile selector: one backend per city, plus the synthetic world             #
# --------------------------------------------------------------------------- #
profile_key = st.sidebar.radio(
    "Data source",
    options=list(PROFILES),
    format_func=lambda k: PROFILES[k].label,
    index=0,
)
# What this app is for, said once. The published site is the report across all
# six cities, fixed at build time; this is one backend live, carrying the raw
# material the site distils away.
st.sidebar.caption(
    "The operator's view: one city's MLflow backend, live, as the last run left it. "
    "[The published site](https://ldele.github.io/mlflow-drift-loop/) is the report: "
    "all six cities on shared axes, fixed at build time."
)
PROFILE = PROFILES[profile_key]
CFG = PROFILE.loop

# The readings that go under each chart. Same prose as the published site, from
# the same module, because two copies of "how to read this" is two readings
# within a month. The thresholds quoted in them come from CFG, so a profile with
# a non-default trigger gets a description of its own loop rather than of the
# shipped one.
GUIDE_VALUES = guides.context(
    CFG,
    horizon_days=PROFILE.location.forecast_lead_days if PROFILE.location else None,
    climatology_days=retrospect.CLIMATOLOGY_DAYS,
    psi_bands={"stable": PSI_STABLE, "significant": PSI_SIGNIFICANT},
    span=guides.replay_span(PROFILES.values()),
)


def guide(key: str) -> None:
    """Put the reading for one chart under it, collapsed.

    An expander rather than a caption: an operator who reads these charts daily
    should not scroll past a paragraph they know, and one seeing them for the
    first time should not have to guess.
    """
    body = guides.markdown(key, GUIDE_VALUES)
    if body:
        with st.expander("How to read this"):
            st.markdown(body)
DB = PROFILE.db_filename
IS_SYNTHETIC = profile_key == "synthetic"

runs = load_runs(DB, CFG.experiment_name)
# The facts a reading quotes that belong to this city: its dates, its run count,
# its first training window.
GUIDE_VALUES.update(guides.city_context(
    PROFILE.label,
    [] if runs.empty else list(runs["as_of"]),
    CFG.monitor_days,
    (PROFILE.replay.champion_train_start, PROFILE.replay.champion_train_end)
    if PROFILE.replay else None,
))
meta = load_run_meta(PROFILE.meta_filename)
drift_date = meta.get("drift_date")

st.title("Air quality drift watch")
if IS_SYNTHETIC:
    st.caption("track → detect drift → retrain challenger → promote &nbsp;·&nbsp; synthetic data")
else:
    st.caption(
        "track → detect drift → retrain challenger → promote &nbsp;·&nbsp; "
        f"forecast weather and CAMS air quality · {meta.get('location', 'Open-Meteo')}"
    )

if runs.empty:
    if profile_key == "scheduled":
        st.warning(
            "No scheduled runs yet. The weekly GitHub Action populates this profile. "
            "Locally: `python scripts/run_scheduled.py --as-of YYYY-MM-DD`."
        )
        st.stop()
    # The MLflow backends are not committed, so on a fresh host they are absent.
    # Offer to generate one in place; a no-op where the backend already has runs.
    script = "run_simulation.py" if IS_SYNTHETIC else "run_openmeteo.py"
    est = "~30s" if IS_SYNTHETIC else "~1 min · fetches Open-Meteo"
    # Scope the run to the city being asked for. Without this the button would
    # rebuild every city, so asking for Delhi would also re-run Kraków and LA.
    city_args = [
        f"--city={name}"
        for name, key in CITY_CLI_NAMES.items()
        if key == profile_key
    ]
    st.warning(f"No data for **{PROFILE.label}** yet.")
    if st.button(f"Generate it now ({est})", type="primary"):
        with st.spinner("Running the pipeline, which populates the MLflow backend…"):
            # The subprocess is a fresh interpreter; ensure it can import the
            # package from src/ even where the project isn't pip-installed (Cloud).
            subprocess.run(
                [sys.executable, str(REPO_ROOT / "scripts" / script), "--fresh", *city_args],
                check=True,
                cwd=str(REPO_ROOT),
                env={**os.environ, "PYTHONPATH": str(REPO_ROOT / "src")},
            )
        st.cache_data.clear()
        st.rerun()
    st.stop()

promoted = runs[runs["tags.promotion_decision"] == "promoted"]
retrained = runs[runs["tags.retrain_triggered"] == "True"]
latest = runs.iloc[-1]
run_by_as_of = dict(zip(runs["as_of"], runs["run_id"]))
st.caption(
    f"{len(runs)} weekly runs, {runs['as_of'].min():%b %Y} to {runs['as_of'].max():%b %Y}."
)

retro = load_retrospective(DB, CFG.experiment_name, profile_key)
age_days, serving_version = champion_age_days(runs)
# What retraining was worth, both ways. The paired reading is the headline, as
# docs/evaluation.md argues, so it goes in the tile row rather than four charts
# down.
value = retrospect.retraining_value(retro) if retro else {}
# The interval travels with the estimate everywhere. Two of the six cities have
# a week-by-week premium that is not distinguishable from zero, and a bare
# "+6.5%" claims the opposite of what the data supports.
intervals = retrospect.retraining_uncertainty(retro) if retro else {}


def interval_caption(key: str, suffix: str = "", compact: bool = False) -> str:
    """Caption carrying the interval, and saying so when it spans zero.

    ``compact`` drops everything but the bracket. Five metrics share a 1240px
    row, leaving a tile caption about 145px before Streamlit truncates with an
    ellipsis, which would cut the long form off mid-interval and hide the
    verdict.
    """
    interval = intervals.get(key)
    if interval is None:
        return suffix.lstrip(" ·")
    if compact:
        # No verdict here. The full reading is on the two-column metric below,
        # which has the room for it.
        return f"[{interval.lo:+.0f}, {interval.hi:+.0f}]"
    verdict = "" if interval.excludes_zero else " · not distinguishable from zero"
    level = 99 if key == "when_it_served" else 95
    return f"{level}% CI [{interval.lo:+.1f}, {interval.hi:+.1f}]{verdict}{suffix}"


# The tile row leads with model health and freshness rather than with counts of
# what the loop did, which say nothing about whether any of it worked.
c1, c2, c3, c4, c5 = st.columns(5)
if retro and retro.champion_skill and not np.isnan(retro.champion_skill[-1]):
    skill = retro.champion_skill[-1]
    c1.metric(
        "Skill, latest window",
        f"{skill:+.0%}",
        f"vs. a {retrospect.CLIMATOLOGY_DAYS}-day daily profile",
        delta_color="off",
    )
else:
    c1.metric(
        "Latest champion R²",
        f"{latest['metrics.champion_r2']:.2f}" if "metrics.champion_r2" in latest else "—",
        f"RMSE {latest['metrics.champion_rmse']:.2f}",
        delta_color="off",
    )
c2.metric(
    "Model in service",
    f"{age_days} days" if age_days is not None else "—",
    f"v{serving_version}" if serving_version else None,
    delta_color="off",
)
c3.metric(
    "Challengers shipped",
    f"{len(promoted)}/{len(retrained)}",
    f"{len(retrained) - len(promoted)} rejected by the gate",
    delta_color="off",
)
c4.metric(
    "Latest max PSI",
    f"{latest['metrics.data_drift_psi']:.2f}",
    # The PSI label reads "significant" on essentially every run of every city,
    # so as a delta it is a constant dressed as a status. The worst feature
    # varies and names which ingredient moved.
    f"worst: {latest['tags.worst_feature']}" if "tags.worst_feature" in latest else None,
    delta_color="off",
)
# The number the loop exists to move. The run count it replaced is still in the
# caption above and in the Runs tab.
if "when_it_served" in value:
    c5.metric(
        "Retraining was worth",
        f"{value['when_it_served']:+.1f}%",
        interval_caption("when_it_served", compact=True),
        delta_color="off",
    )
else:
    c5.metric(
        "Retraining was worth",
        "—",
        "nothing promoted yet" if retro else "needs a replayable city",
        delta_color="off",
    )

tab_loop, tab_dist, tab_model, tab_sweep, tab_registry, tab_table = st.tabs(
    ["Drift loop", "Feature drift", "Model", "Knob sweep", "Registry", "Runs"]
)

# --------------------------------------------------------------------------- #
# Tab: the drift loop story                                                   #
# --------------------------------------------------------------------------- #
with tab_loop:
    story = (
        "**Top to bottom:** the weather moves away from what the champion was trained "
        "on, its error crosses the bar, a challenger is trained and examined on a week "
        "neither has seen, and it takes over if it wins."
    )
    if profile_key == "synthetic":
        story += " The shaded band is everything after the engineered regime shift."
    elif profile_key == "scheduled":
        story += (
            " Each point is one **scheduled run** of the live loop."
        )
    else:  # one of the cities
        story += CITY_STORY.get(profile_key, "")
    st.markdown(story)

    fig = theme.base_figure("Data drift: PSI per feature against the champion's training window", "PSI")
    theme.drift_region(fig, drift_date, runs["as_of"].max())
    # DRIFT_FEATURES, not FEATURES: the two cyclical hour terms are fitted but
    # carry no PSI, because every monitoring window contains all 24 hours and
    # their distribution is fixed by construction.
    for feature in DRIFT_FEATURES:
        col = f"metrics.psi_{feature}"
        if col in runs:
            theme.line(fig, runs["as_of"], runs[col], feature, theme.FEATURE_COLOR[feature])
    theme.threshold(fig, runs["as_of"], PSI_SIGNIFICANT, f"significant ({PSI_SIGNIFICANT})")
    st.plotly_chart(fig, width="stretch")
    guide("psi")

    # The trigger in µg/m³ rather than as a ratio. `error ÷ baseline` hides that
    # the denominator resets on every promotion, and since retrains fire in the
    # dirty season each champion inherits a higher bar that never comes back
    # down. Plotting both in the same units puts the staircase on the axis.
    fig = theme.base_figure(
        "The retrain trigger: champion error against the bar it must cross", "µg/m³"
    )
    theme.drift_region(fig, drift_date, runs["as_of"].max())
    fig.add_scatter(
        x=runs["as_of"], y=runs["metrics.champion_baseline_rmse"] * CFG.perf_drift_threshold,
        name=f"bar ({CFG.perf_drift_threshold}× baseline)", mode="lines",
        line=dict(color=theme.CRITICAL, width=2, dash="dot", shape="hv"),
    )
    theme.line(fig, runs["as_of"], runs["metrics.champion_rmse"], "champion error", theme.SERIES[0])
    if not retrained.empty:
        theme.events(
            fig, retrained["as_of"], retrained["metrics.champion_rmse"],
            "retrain triggered", theme.WARNING, symbol="circle",
        )
    st.plotly_chart(fig, width="stretch")
    guide("trigger")
    st.caption(
        "Every promotion resets the bar. A marker below it is the second alarm, which fires "
        "when the model falls too far behind a plain daily profile of recent air."
    )

    if retro and retro.champion_skill:
        fig = theme.base_figure(
            f"What the model is worth: skill against a {retrospect.CLIMATOLOGY_DAYS}-day daily profile",
            "skill",
        )
        theme.drift_region(fig, drift_date, runs["as_of"].max())
        theme.line(fig, runs["as_of"], retro.champion_skill, "skill", theme.SERIES[2])
        theme.threshold(fig, runs["as_of"], 0.0, "0 · no better than the baseline")
        st.plotly_chart(fig, width="stretch")
        guide("skill")
        st.caption(
            "0 is a tie with a rule of thumb built from recent air. Above it the model wins."
        )

        # One curve per promoted version, lined up on the day it took over. The
        # logged champion error is a single line across every champion, so no
        # individual model's decay is visible in it.
        if retro.promoted_at:
            fig = theme.base_figure(
                "How each model ages: every promoted version, from the day it took over",
                "skill",
            )
            # Read off the runs rather than assumed: the cadence is a config
            # knob, and hard-coding seven would mislabel any other setting.
            step_days = (retro.as_of[1] - retro.as_of[0]).days if len(retro.as_of) > 1 else 7
            for version, promoted_on in sorted(retro.promoted_at.items()):
                start = retro.as_of.index(promoted_on) + 1
                skills = retro.version_skill[version][start:]
                if not skills:
                    continue
                serving = str(version) == str(serving_version)
                fig.add_scatter(
                    x=[i * step_days / 7 for i in range(len(skills))], y=skills,
                    name=f"v{version}", mode="lines",
                    line=dict(
                        color=theme.SERIES[1] if serving else theme.SERIES[0],
                        width=2.8 if serving else 1.6,
                    ),
                    opacity=1.0 if serving else 0.45,
                )
            fig.update_xaxes(title=dict(text="weeks in service", font=dict(color=theme.MUTED, size=11)))
            st.plotly_chart(fig, width="stretch")
            guide("decay")
            st.caption(
                "Each line runs on past the model's retirement. The version serving now is solid."
            )

    fig = theme.base_figure("Champion vs. challenger on the held-out window (RMSE, lower is better)", "RMSE")
    # The column only exists once at least one challenger has been trained; on a
    # profile with only "none" cycles (e.g. a fresh Scheduled backend) it's absent.
    if "metrics.challenger_rmse" in runs.columns:
        judged = runs.dropna(subset=["metrics.challenger_rmse"])
    else:
        judged = runs.iloc[:0]
    if judged.empty:
        st.info("No challenger has been trained yet: performance drift never crossed the threshold.")
    else:
        theme.drift_region(fig, drift_date, runs["as_of"].max())
        theme.line(fig, judged["as_of"], judged["metrics.champion_rmse_holdout"], "champion", theme.SERIES[0])
        theme.line(fig, judged["as_of"], judged["metrics.challenger_rmse"], "challenger", theme.SERIES[1])
        if not promoted.empty:
            theme.events(
                fig, promoted["as_of"], promoted["metrics.challenger_rmse"], "promoted", theme.GOOD
            )
        st.plotly_chart(fig, width="stretch")
        guide("holdout")
        st.caption(
            "The rival takes over only if it wins by more than "
            f"{CFG.promotion_margin:.0%} on a week neither model has seen."
        )

    # Does passing the exam predict anything? The margin the gate decided on
    # cannot also be the evidence it decided well, so this is the out-of-sample
    # check: what each winner delivered against the model it displaced, scored
    # on the windows it went on to serve.
    if retro and retro.gate:
        st.markdown("#### Did the exam predict anything?")
        st.plotly_chart(
            theme.gate_scatter(retro.gate, retrospect.GATE_LONG_WEEKS), width="stretch"
        )
        guide("gate")
        summary = retrospect.gate_summary(retro.gate)
        short, long = summary["short"], summary["long"]
        parts = []
        if short["n"]:
            parts.append(
                f"Over {short['n']} promotion{'s' if short['n'] != 1 else ''} that served under "
                f"{retrospect.GATE_LONG_WEEKS} weeks the exam promised {short['exam']:+.1%} and "
                f"delivered {short['delivered_served']:+.1%}, with {short['harmful_served']} of {short['n']} "
                "leaving the city worse off."
            )
        if long["n"]:
            parts.append(
                f"Over {long['n']} that served {retrospect.GATE_LONG_WEEKS} weeks or more it "
                f"promised {long['exam']:+.1%} and delivered {long['delivered_served']:+.1%}, with "
                f"{long['harmful_served']} of {long['n']} harmful."
            )
        st.caption(
            " ".join(parts)
        )
        if len(retro.gate) < 4:
            st.caption(
                f"Only {len(retro.gate)} promotions here, which is too few to read as "
                "calibration on its own. The pooled version across all six cities is on the "
                "published site."
            )

# --------------------------------------------------------------------------- #
# Tab: feature distributions (the "why" behind PSI)                           #
# --------------------------------------------------------------------------- #
with tab_dist:
    # The physical story first, because PSI is a summary of it rather than the
    # other way round: "0.25, significant" is not a picturable quantity, and
    # "fourteen degrees colder than anything the model was shown" is.
    band = load_training_band(DB, CFG.experiment_name, profile_key)
    if retro and retro.feature_means and band:
        stats, train_start, train_end = band
        st.markdown("#### What changed in the world")
        st.markdown(
            f"Each weather input in its own units, averaged over every {CFG.monitor_days}-day "
            "window. The band is the middle 80% of that average while the first model was "
            f"trained ({train_start:%Y-%m-%d} to {train_end:%Y-%m-%d})."
        )
        st.plotly_chart(
            theme.factor_small_multiples(
                retro.as_of, retro.feature_means, stats, DRIFT_FEATURES
            ),
            width="stretch",
        )
        guide("factors")
        st.divider()

    st.markdown("#### The distributions PSI is summarising")
    st.markdown(
        "How each feature's distribution in one window (filled) has moved away from "
        "the champion's training window (outline). This is what a data-drift "
        "monitor like Evidently shows, logged as an artifact every run."
    )
    options = list(runs["as_of"])
    picked = st.selectbox(
        "Run (as-of date)", options, index=len(options) - 1,
        format_func=lambda d: d.strftime("%Y-%m-%d"), key="dist_run",
    )
    _, report = load_monitoring(DB, CFG.experiment_name, run_by_as_of[picked])

    # Only what this run's artifact carries. A report is written once, at the
    # time of the run, and the feature list has grown since: the live schedule's
    # backend was populated when the model had three features, so indexing
    # DRIFT_FEATURES into it raised a KeyError. An old run renders what it has
    # and names what it lacks.
    shown = [f for f in DRIFT_FEATURES if f in report]
    missing = [f for f in DRIFT_FEATURES if f not in report]
    if missing:
        st.info(
            f"This run predates {', '.join(missing)}. Its drift report was written when the "
            f"model had {len(shown)} features, and reports are not rewritten after the fact."
        )

    # Three panels a row rather than one row of six: at six across, each
    # histogram is too narrow to read the shift the PSI number is summarising.
    per_row = 3
    for start in range(0, len(shown), per_row):
        chunk = shown[start : start + per_row]
        for col, feature in zip(st.columns(per_row), chunk):
            entry = report[feature]
            label, color_ = psi_status(entry["psi"])
            with col:
                st.markdown(f"**{feature}**")
                st.markdown(
                    f"<span style='color:{color_};font-weight:600'>PSI {entry['psi']:.2f} · {label}</span>"
                    f"<br><span style='color:{theme.MUTED};font-size:0.85em'>"
                    f"mean {entry['reference_mean']:.1f} → {entry['current_mean']:.1f}</span>",
                    unsafe_allow_html=True,
                )
                fig = theme.hist_overlay(
                    entry["edges"], entry["reference_counts"], entry["current_counts"],
                    theme.FEATURE_COLOR[feature],
                )
                st.plotly_chart(fig, width="stretch", key=f"hist_{feature}")

    # Once, under the whole grid rather than once per feature: the reading is
    # about what a histogram pair means, which is the same for all of them.
    guide("distributions")

# --------------------------------------------------------------------------- #
# Tab: the model itself                                                        #
# --------------------------------------------------------------------------- #
with tab_model:
    versions = load_versions(DB, CFG.experiment_name, CFG.registered_model_name)

    # --- what the model actually is, read out of the code rather than retyped ---
    _pipeline = build_pipeline()
    _val_fraction = inspect.signature(train_model).parameters["val_fraction"].default
    _estimator = " → ".join(type(step).__name__ for _, step in _pipeline.steps)

    st.markdown("#### The model")
    spec_col, param_col = st.columns(2)
    with spec_col:
        st.markdown(
            f"""
| | |
|---|---|
| estimator | `{_estimator}(alpha={_pipeline.named_steps["ridge"].alpha:g})` |
| features | `{"`, `".join(FEATURES)}` |
| target | `{TARGET}` (µg/m³) |
| training | chronological {(1 - _val_fraction):.0%}/{_val_fraction:.0%} tail split, refit on the full window |
| baseline | RMSE on the held-out tail, never a random split |
"""
        )
        st.caption(
            "Ridge on six weather features plus the hour of day, simple on purpose: the "
            "subject is the loop around the model."
        )
    with param_col:
        st.markdown(
            f"""
| | |
|---|---|
| monitor window | `{CFG.monitor_days} days` |
| challenger training | `{CFG.challenger_train_days} days` |
| holdout | `{CFG.holdout_days} days` |
| retrain trigger | `error ÷ baseline > {CFG.perf_drift_threshold}` |
| PSI significant | `> {CFG.psi_threshold}` (stable < {PSI_STABLE}) |
| promotion margin | `> {CFG.promotion_margin:.0%}` |
"""
        )
        st.caption(
            "Identical for every city, so a city's behaviour reflects its weather and not "
            "its tuning."
        )

    # --- baselines + alpha sweep, from scripts/benchmark.py ---
    bench_path = REPO_ROOT / "outputs" / f"benchmark_{profile_key}.json"
    if bench_path.exists():
        bench = json.loads(bench_path.read_text(encoding="utf-8"))
        st.markdown("#### Does it beat the baselines?")
        baselines = sum(
            1 for s in bench["scored"] if s["name"] not in ("champion_served", "champion_frozen")
        )
        st.markdown(
            f"Median error across the {bench['windows']} monitoring windows of "
            f"{bench['monitor_days']} days each, so the served champion, the "
            f"never-retrained champion and {baselines} reference predictors are directly "
            "comparable. Lower is better."
        )
        table = pd.DataFrame(
            [
                {
                    "predictor": s["name"],
                    "median RMSE": round(s["median_rmse"], 2),
                    "sees past PM2.5": "yes" if s["uses_past_target"] else "",
                    "what it does": s["detail"],
                }
                for s in bench["scored"]
            ]
        )
        st.dataframe(table, hide_index=True, width="stretch")
        guide("benchmark")

        # What retraining was worth, both ways. The across-replay figure alone
        # misleads: it compares one median against another, so in a city that
        # promotes nothing until week 14 of 20 most windows compare the first
        # model against itself, both medians land on the same value, and it
        # reads 0.0% while every window a retrained model served improved.
        served = next((s for s in bench["scored"] if s["name"] == "champion_served"), None)
        frozen = next((s for s in bench["scored"] if s["name"] == "champion_frozen"), None)
        across = value.get("across_replay")
        if across is None and served and frozen:
            across = (1 - served["median_rmse"] / frozen["median_rmse"]) * 100
        if across is not None:
            st.markdown("##### So was retraining worth it?")
            paired, unpaired = st.columns(2)
            if "when_it_served" in value:
                paired.metric(
                    "Week by week",
                    f"{value['when_it_served']:+.1f}%",
                    interval_caption(
                        "when_it_served",
                        f" · over the {value['served_windows']} weeks a retrained model was "
                        f"serving · won {value['served_win_rate']:.0f}% of them",
                    ),
                    delta_color="off",
                )
            else:
                paired.metric("Week by week", "—", "nothing retrained has served yet",
                              delta_color="off")
            unpaired.metric(
                "Across the whole replay",
                f"{across:+.1f}%",
                f"median of all {value.get('windows', len(runs))} windows against a frozen model",
                delta_color="off",
            )
            st.caption(
                "**Trust the first when they disagree.** It compares the two models inside "
                "each week a retrained model was serving. The second also counts every week "
                "before the first promotion, when the model is compared with itself."
            )
            if across < -0.05:
                st.warning(
                    "Negative across the replay: retraining raised the error here."
                )

        # The comparison above is against a model never retrained, so it cannot
        # tell the loop's alarms and exam from the act of retraining. Two
        # calendars can. A committed snapshot, so its shipped arm has to match
        # this replay's figure first, as the site checks too.
        cal = load_calendar(PROFILE.label)
        if cal and "when_it_acted" in value and "shipped" in cal["arms"]:
            shipped = cal["arms"]["shipped"]
            snapshot = round(float(shipped["premium"]), 1)
            if abs(snapshot - round(value["when_it_acted"], 1)) > 0.1:
                st.warning(
                    f"The calendar test is out of date for {PROFILE.label}: it reports "
                    f"{snapshot:+.1f}% where this replay measures "
                    f"{value['when_it_acted']:+.1f}%. Re-run `scripts/calendar_baseline.py`."
                )
            else:
                st.markdown("##### Would retraining every week have done as well?")
                st.markdown(
                    "The loop beside two calendars that train a new model every week. One ships "
                    "it only if it passes the same exam, the other always ships it. Each figure "
                    "is the gap in forecast error in a typical week, over the weeks the two "
                    "forecasts differ."
                )
                for col, key, label in zip(
                    st.columns(2),
                    ("weekly_refit_vs_shipped", "weekly_exam_vs_weekly_refit"),
                    ("Weekly refit against the loop", "Weekly, exam against no exam"),
                    strict=True,
                ):
                    row = cal["comparisons"].get(key)
                    if row is None or pd.isna(row["acted"]):
                        col.metric(label, "—", "too few weeks differ", delta_color="off")
                        continue
                    verdict = (
                        " · not distinguishable from zero" if row["reading"] == "not shown" else ""
                    )
                    col.metric(
                        label,
                        f"{row['acted']:+.1f}%",
                        f"95% CI [{row['acted_lo']:+.1f}, {row['acted_hi']:+.1f}]{verdict}",
                        delta_color="off",
                    )
                refit = cal["verdicts"]["weekly_refit_vs_shipped"]
                exam = cal["verdicts"]["weekly_exam_vs_weekly_refit"]
                weekly = cal["arms"].get("weekly_refit", {})
                st.caption(
                    f"**Positive means the first-named forecast better.** Here the loop trained "
                    f"{int(shipped['retrains'])} models in {int(shipped['runs'])} weeks, the "
                    f"weekly calendar {int(weekly.get('retrains', shipped['runs']))}. Across all "
                    f"{refit['cities']} cities tested, the weekly refit beat the loop in "
                    f"{_none(refit['better'])} and lost in {_none(refit['worse'])}, and the exam "
                    f"cost accuracy in {_none(exam['worse'])} and helped in "
                    f"{_none(exam['better'])}. The published site charts all of them."
                )

        # Why each week missed, which says whether a retrain could have helped at
        # all. The same committed snapshot the site reads, held to the same check.
        sp = load_split(PROFILE.label)
        if sp and "when_it_acted" in value:
            row = sp["city"]
            snapshot = round(float(row["replay_premium"]), 1)
            if abs(snapshot - round(value["when_it_acted"], 1)) > 0.1:
                st.warning(
                    f"The split of each week's error is out of date for {PROFILE.label}: it "
                    f"reports {snapshot:+.1f}% where this replay measures "
                    f"{value['when_it_acted']:+.1f}%. Re-run `scripts/split_error.py --split`."
                )
            else:
                st.markdown("##### Why was each week's forecast wrong?")
                st.markdown(
                    "Each week's error, split three ways: what a same-day weather forecast would "
                    "have removed, what a model refitted around that week would have removed, and "
                    "what neither removes. Each figure is a share of this city's squared error "
                    "over the replay, with its 95% interval."
                )
                for col, (part, label) in zip(st.columns(3), theme.SPLIT_LABEL.items(),
                                              strict=True):
                    col.metric(
                        label.capitalize(),
                        f"{100 * row[part]:.0f}%",
                        f"95% CI [{100 * row[f'{part}_lo']:.0f}, {100 * row[f'{part}_hi']:.0f}]",
                        delta_color="off",
                    )
                st.plotly_chart(theme.split_weeks(sp["weeks"]), width="stretch")
                guide("split_city")
                reach = 100 * float(row["reach"])
                reached = (f"recovers {reach:.0f}% of it here" if reach >= 0
                           else "recovers none of it here: it made the forecast worse")
                st.caption(
                    f"**The relation part is a ceiling.** It comes from a refit that has seen "
                    f"the week; a refit on the 180 days before each week {reached}. Of the "
                    f"{int(row['retrain_weeks'])} weeks the loop retrained, "
                    f"{_none(int(row['retrain_weeks_relation']))} were mostly the relation "
                    f"moving. The published site compares all fifteen cities."
                )

        alpha = bench.get("alpha")
        if alpha and alpha.get("curve"):
            st.markdown("#### Choosing alpha")
            st.markdown(
                f"Forward-chaining {alpha['n_splits']}-fold cross-validation over the training "
                f"window: no fold trains on rows that follow the ones it scores."
            )
            curve = pd.DataFrame(alpha["curve"], columns=["alpha", "cv_rmse"])
            fig = theme.base_figure(None, "CV RMSE", height=280)
            fig.add_scatter(
                x=curve["alpha"], y=curve["cv_rmse"], mode="lines+markers", name="CV RMSE"
            )
            fig.update_xaxes(type="log", title_text="alpha (log scale)")
            fig.add_vline(x=alpha["shipped"], line_dash="dot",
                          annotation_text=f"library default {alpha['shipped']:g}")
            fig.add_vline(x=alpha["best"], line_dash="dash",
                          annotation_text=f"best {alpha['best']:g}")
            st.plotly_chart(fig, width="stretch")
            guide("alpha_sweep")
            penalty = alpha.get("penalty_pct")
            caption = f"Alpha {alpha['best']:g} scored best"
            if penalty is not None:
                caption += (
                    f"; the library default of {alpha['shipped']:g} would cost {penalty:.1f}% "
                    "error. The loop makes this choice again at every fit."
                )
            st.caption(caption)
    else:
        st.info(
            f"No benchmark for **{PROFILE.label}** yet. Run "
            f"`python scripts/benchmark.py --city all` to score it against the baselines."
        )

    # Placed before the coefficient panels because it answers what they cannot:
    # which ingredient actually drives the prediction.
    importance = (
        load_importance(
            DB, CFG.experiment_name, profile_key,
            int(serving_version), runs["as_of"].iloc[-1].isoformat(),
        )
        if serving_version is not None
        else None
    )
    if importance:
        st.markdown("#### What moves the prediction")
        st.markdown(
            "How far the prediction moves, in µg/m³, when each input moves by one of its own "
            f"standard deviations, for v{serving_version} over the most recent window."
        )
        st.plotly_chart(theme.importance_bars(*importance), width="stretch")
        guide("importance")
        st.caption(
            "Boundary layer height is missing: Open-Meteo does not archive it at a "
            "seven-day lead, so shortwave radiation stands in for it."
        )

    st.markdown("#### Coefficient evolution, a direct picture of concept drift")
    st.markdown(
        "One slope per weather input, in its own units (PM2.5 per °C, per m/s, per %RH, "
        "per mm, per hPa, per W/m²), for each registered model. Concept drift is these "
        "slopes changing between retrains."
    )
    st.caption(
        "One panel per input because the units are not comparable. The two hour-of-day "
        "terms are fitted but not drawn."
    )
    if versions.empty or versions["coef_temperature"].isna().all():
        st.info("No coefficient tags found. Re-run `scripts/run_simulation.py --fresh`.")
    else:
        st.plotly_chart(
            theme.coef_small_multiples(versions, DRIFT_FEATURES), width="stretch"
        )
        guide("coefficients")
        show = versions[["version", "alias", "train_end", *[f"coef_{f}" for f in FEATURES], "coef_intercept"]]
        st.dataframe(
            show.rename(columns={"train_end": "trained through"}),
            width="stretch", hide_index=True,
        )

    st.divider()
    st.markdown("#### Champion fit on the monitored window")
    options = list(runs["as_of"])
    picked = st.selectbox(
        "Run (as-of date)", options, index=len(options) - 1,
        format_func=lambda d: d.strftime("%Y-%m-%d"), key="fit_run",
    )
    preds, _ = load_monitoring(DB, CFG.experiment_name, run_by_as_of[picked])
    resid = preds["actual"] - preds["predicted"]
    rmse = float(np.sqrt(np.mean(resid**2)))
    mae = float(np.mean(np.abs(resid)))
    ss_res = float(np.sum(resid**2))
    ss_tot = float(np.sum((preds["actual"] - preds["actual"].mean()) ** 2))
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else float("nan")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("RMSE", f"{rmse:.2f}")
    m2.metric("MAE", f"{mae:.2f}")
    m3.metric("R²", f"{r2:.2f}")
    m4.metric("Hours scored", len(preds))

    left, right = st.columns([1, 1])
    with left:
        st.plotly_chart(
            theme.scatter_fit(preds["predicted"], preds["actual"], theme.SERIES[0]),
            width="stretch",
        )
        guide("fit_scatter")
    with right:
        st.plotly_chart(
            theme.residual_series(preds["timestamp"], resid, theme.SERIES[0]),
            width="stretch",
        )
        guide("residuals")
    st.caption(
        "Compare an early run with a late one: before drift the points sit on the diagonal "
        "and residuals around zero."
    )

# --------------------------------------------------------------------------- #
# Tab: knob sweep                                                              #
# --------------------------------------------------------------------------- #
with tab_sweep:
    sweep_path = REPO_ROOT / "outputs" / "sweep.csv"
    if not IS_SYNTHETIC:
        st.info(
            "The knob sweep runs on the simulated city only, where the cause of drift is "
            "known. Switch to the Synthetic profile in the sidebar to see it."
        )
    elif not sweep_path.exists():
        st.info("Run `python scripts/sweep_knobs.py` to generate this.")
    else:
        sweep = pd.read_csv(sweep_path)
        st.markdown(
            "Each knob should move its own alarm only. `feature_shift` changes the weather "
            "(the PSI check sees it); `drift_strength` changes how weather becomes pollution "
            "(only the champion's error sees it)."
        )
        left, right = st.columns(2)
        for column, name, driven, guide_key in (
            (left, "feature_shift", "psi_rel", "control_covariate"),
            (right, "drift_strength", "perf_rel", "control_concept"),
        ):
            group = sweep[sweep["sweep"] == name]
            fig = theme.base_figure(f"Sweeping {name}", "reading, × of knob at zero")
            fig.update_layout(hovermode="x")
            theme.line(fig, group["level"], group["psi_rel"], "max PSI", theme.SERIES[0])
            theme.line(fig, group["level"], group["perf_rel"], "perf drift ratio", theme.SERIES[1])
            for series, color in (("psi_rel", theme.SERIES[0]), ("perf_rel", theme.SERIES[1])):
                fig.add_bar(  # the lowest and highest simulated year, as the reading says
                    x=group["level"], y=group[f"{series}_hi"] - group[f"{series}_lo"],
                    base=group[f"{series}_lo"], width=0.02, marker_color=color,
                    showlegend=False, hoverinfo="skip",
                )
            fig.update_layout(barmode="overlay")
            fig.update_xaxes(title=dict(text=f"{name} level", font=dict(color=theme.MUTED, size=11)))
            column.plotly_chart(fig, width="stretch")
            column.caption(f"`{driven}` monotonically increasing: **{group[driven].is_monotonic_increasing}**")
            # `with`, not `column.expander`: guide() writes through the bare `st`
            # namespace, which only lands in the column inside a context manager.
            with column:
                guide(guide_key)

# --------------------------------------------------------------------------- #
# Tab: registry                                                                #
# --------------------------------------------------------------------------- #
with tab_registry:
    st.markdown(
        f"Registered model **`{CFG.registered_model_name}`**. MLflow 3 replaced "
        "Staging/Production stages with aliases, so a promotion moves the `champion` "
        "alias onto a new version."
    )
    versions = load_versions(DB, CFG.experiment_name, CFG.registered_model_name)
    if versions.empty:
        st.info("No registered versions yet.")
    else:
        st.dataframe(
            versions[["version", "alias", "train_start", "train_end", "baseline_rmse", "n_rows"]],
            width="stretch", hide_index=True,
        )

    st.markdown("**Promotion history**")
    if promoted.empty:
        st.info("No promotions yet.")
    else:
        st.dataframe(
            promoted[
                ["as_of", "tags.champion_version", "metrics.champion_rmse_holdout",
                 "metrics.challenger_rmse", "metrics.performance_gap"]
            ].rename(
                columns={
                    "tags.champion_version": "new champion v",
                    "metrics.champion_rmse_holdout": "old champion RMSE",
                    "metrics.challenger_rmse": "challenger RMSE",
                    "metrics.performance_gap": "gap",
                }
            ),
            width="stretch", hide_index=True,
        )

# --------------------------------------------------------------------------- #
# Tab: raw run table                                                           #
# --------------------------------------------------------------------------- #
with tab_table:
    st.caption("Every scheduled run, as logged to MLflow.")
    cols = {
        "as_of": "as_of",
        "metrics.data_drift_psi": "max PSI",
        "tags.worst_feature": "worst feature",
        "metrics.champion_rmse": "champion RMSE",
        "metrics.champion_mae": "champion MAE",
        "metrics.champion_r2": "champion R²",
        "metrics.perf_drift_ratio": "perf drift",
        "tags.retrain_triggered": "retrained",
        "metrics.challenger_rmse": "challenger RMSE (holdout)",
        "tags.promotion_decision": "decision",
        "tags.champion_version": "champion v",
    }
    present = {k: v for k, v in cols.items() if k in runs.columns}
    st.dataframe(runs[list(present)].rename(columns=present), width="stretch", hide_index=True)

st.divider()
st.caption("Same data in the MLflow UI:  `mlflow ui --backend-store-uri sqlite:///mlflow.db`")
