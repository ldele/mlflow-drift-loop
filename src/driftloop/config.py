"""Configuration objects and the column contract shared across the project."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

# The data-layer contract: every implementation returns exactly these columns.
TIMESTAMP = "timestamp"

# Observed weather, and the only things that can drift: covariate drift here
# means these distributions moved. Chosen for the physics of how pollution
# accumulates and clears rather than for what is easy to fetch --
# shortwave_radiation drives the daytime convective mixing that dilutes PM2.5,
# surface_pressure catches the subsidence inversions that trap it, and
# precipitation scavenges it out of the air.
#
# Boundary layer height would be the single best feature here and is not in the
# list, because Open-Meteo does not archive previous model runs for it. At a
# seven-day lead it comes back null, so it cannot be used without abandoning the
# forecast framing.
DRIFT_FEATURES = [
    "temperature",
    "wind_speed",
    "humidity",
    "precipitation",
    "surface_pressure",
    "shortwave_radiation",
]

# The clock, on a circle so hour 23 sits next to hour 0. Derived from the
# timestamp rather than observed, so it cannot drift: every monitoring window
# contains all 24 hours, and a PSI on it would be flat forever. That is why it
# is excluded from DRIFT_FEATURES and present in FEATURES -- the diurnal cycle
# is most of what the climatology baseline was beating the model with.
CYCLICAL_FEATURES = ["hour_sin", "hour_cos"]

FEATURES = [*DRIFT_FEATURES, *CYCLICAL_FEATURES]
TARGET = "pm25"
COLUMNS = [TIMESTAMP, *FEATURES, TARGET]


@dataclass(frozen=True)
class SyntheticConfig:
    """Knobs for the synthetic world.

    Two *independent* knobs, matching the two independent drift signals:

    - ``drift_strength`` shifts the coefficients of ``f`` in ``y = f(x) + noise``.
      The world's features look the same, but the learned relationship is wrong.
      This is concept drift -> it moves the *performance* signal.
    - ``feature_shift`` shifts the feature distributions themselves (stagnant,
      cooler, damper air after the drift date). This is covariate drift -> it
      moves the *data drift* (PSI) signal.

    Holding one at 0 and sweeping the other is what demonstrates the two
    detectors are independent (see ``scripts/sweep_knobs.py``).
    """

    origin: pd.Timestamp = pd.Timestamp("2025-01-01")
    horizon: pd.Timestamp = pd.Timestamp("2025-12-31")
    drift_date: pd.Timestamp = pd.Timestamp("2025-09-15")
    transition_days: float = 10.0
    drift_strength: float = 1.0
    feature_shift: float = 1.0
    noise_sigma: float = 3.0
    seed: int = 7


@dataclass(frozen=True)
class LoopConfig:
    """Windowing and decision thresholds for one scheduled run."""

    # Which model the loop trains. "ridge" ships and produced every published
    # number; "gbm" is set only by scripts/ablate_model.py.
    model_kind: str = "ridge"
    # Hyper-parameters for it, or None for the shipped defaults. Set only by the
    # ablation, which tunes both model classes on the same protocol so that a
    # difference between them cannot be a difference in how hard each was tuned.
    model_params: dict | None = None
    # Whether the loop chooses the Ridge penalty at every fit, by forward-chaining
    # CV over the training window it is about to use, instead of taking the
    # library default.
    #
    # D5 is why this exists. `alpha=1.0` is a default nobody chose; it costs 11.9%
    # accuracy in Delhi and supplies 21.6 of that city's 49.4 headline points, so
    # a loop running at it spends much of its retraining budget compensating for
    # its own regularisation. Tuning per fit makes the setting adjust with the
    # data, which is what the rest of the loop already claims to do.
    #
    # Off in a bare LoopConfig and on in every shipped profile (`SHIPPED` below,
    # docs/DECISIONS.md D5). The figures published before 2026-11-10 were produced
    # with it off, and the sweeps that measured the five mechanisms still pin it
    # off (`FIRST_SHIPPED`), so they keep describing the loop they were run on.
    # Ridge only: the tree's hyper-parameters come from `model_params`.
    tune_alpha: bool = False
    # Whether the baseline RMSE is scored by a model whose penalty was tuned on
    # the rows before the tail that scores it. Off, the penalty is chosen on the
    # whole window, tail included, so the retrain alarm's denominator is slightly
    # flattered. Off everywhere: the published figures were produced that way, and
    # scripts/correction.py measures what switching it on changes.
    baseline_tunes_apart: bool = False

    # Rolling window used to monitor the champion and to measure data drift.
    monitor_days: int = 14
    # How much recent history a challenger is trained on. 180, not 45: PM2.5 is
    # seasonal, and a challenger trained on six weeks sees one season, then
    # serves into the next and loses to the model it replaced. A replay stopping
    # at the winter peak hid that; a full annual replay exposed it.
    challenger_train_days: int = 180
    # Most-recent slice, held out from the challenger so both models are judged
    # on data neither of them trained on.
    holdout_days: int = 7

    # Retrain trigger: champion RMSE on the monitor window against its RMSE at
    # training time. 1.25 means the model got 25% worse.
    #
    # This trigger ratchets, which is the failure the project is built around.
    # The denominator is the champion's own baseline, so every promotion resets
    # it, and promotions happen at the seasonal peak, so each new champion
    # inherits a higher bar. A challenger trained on a calmer stretch can lower
    # it, and does once in Kraków and three times in Delhi, but never by enough
    # to matter: Kraków still spends its last 30 of 48 runs unable to fire at
    # any error. Kept as the cheap first check.
    perf_drift_threshold: float = 1.25
    # The second trigger, which a promotion cannot move: skill against a 30-day
    # hour-of-day profile of recent pollution. -0.5 reads as the champion being
    # 50% worse than the cheap alternative.
    #
    # Scale-free on purpose. An absolute RMSE floor was the other candidate and
    # cannot be built: waking Los Angeles, whose deaf stretch tops out at
    # 18 µg/m³, needs a floor below 18, where Delhi fires on 100% of runs and
    # Johannesburg on 80%. Nothing sits in between, so an absolute floor is a
    # per-city knob and the cities stop being comparable.
    #
    # None disables it. Every shipped profile sets it to -0.5 (`SHIPPED` below),
    # the one setting the sweeps found to harm no city. It is kept as a bound on
    # how long the loop can go without firing, not as an accuracy gain: that gain
    # did not repeat on the tuned loop (docs/DECISIONS.md D1).
    skill_floor: float | None = None
    # The third trigger, and the only one that does not wait to be told the
    # model is failing: re-sit the promotion exam when the serving champion's
    # certificate has expired, whatever every drift signal says.
    #
    # Both other triggers ask "has something gone wrong", which a ratcheted
    # ratio and a saturating PSI can both answer "no" forever. This asks "when
    # was this model last examined on data it had never seen", which no amount
    # of promoting models can change the answer to. A champion is certified by
    # passing an exam: on promotion, and again every time it beats a challenger.
    # A version that has never been examined dates from the end of its own
    # training data, so a bootstrap champion is already `holdout_days` stale on
    # the day it starts serving, which is true of it.
    #
    # 35 days is the measured shelf life of the exam rather than a round number:
    # gate_summary puts the seven-day holdout's calibration at roughly five
    # weeks, so this re-examines a model as its certificate lapses.
    #
    # None disables it, which is the behaviour every published number was
    # produced under.
    recertify_days: int | None = None
    # PSI above this counts as a significant feature-distribution shift.
    # (Industry convention: <0.10 stable, 0.10-0.25 moderate, >0.25 significant.)
    psi_threshold: float = 0.25
    # A challenger must beat the champion by this fraction to be promoted.
    promotion_margin: float = 0.05
    # And, when this is set, must beat it by that much with the holdout window's
    # own uncertainty taken into account.
    #
    # The gate compares two RMSEs on one seven-day window of autocorrelated
    # hourly data and promotes on the bare difference. That is a decision made on
    # a point estimate, which is the error this project corrected everywhere it
    # publishes a number and never applied to the decision itself. Measured over
    # the 28 shipped promotions, 11 have an exam margin whose interval reaches
    # below the 5% they were supposed to clear and 6 reach below zero. Los
    # Angeles promoted on +21.9% [-6.9, +32.3] and delivered -6.7%.
    #
    # Set to a one-sided confidence (0.95 reads as "95% sure the margin is real")
    # and a challenger must clear `promotion_margin` at the lower bound as well
    # as at the point estimate. Strictly an additional hurdle: it can only ever
    # block a promotion the existing rule allowed, never create one.
    #
    # None disables it, which is the behaviour every published number was
    # produced under.
    promotion_confidence: float | None = None

    # How long a promotion stays provisional. Set, and this many days after a
    # promotion the new champion is scored against the model it displaced on a
    # window that postdates them both, and loses its place if it is worse.
    #
    # Every other mechanism here treats promotion as final and tries to make the
    # one decision better: fire the trigger sooner, sit the exam more often,
    # judge it harder. All four measured out neutral or harmful, because the
    # loop retries until a challenger passes and no per-attempt rule can price
    # the number of attempts (docs/DECISIONS.md D3).
    #
    # This does not try to make the decision better. It makes the decision
    # reversible, which is the one thing a retry loop's bias cannot survive: the
    # luck that got a challenger through the exam does not repeat on a window
    # chosen in advance, so a promotion that was noise shows up as one.
    #
    # It is a check rather than a selection, and that is why it is not the gate
    # fix over again. Nothing is being maximised: one model is compared with one
    # alternative, once, at a time fixed before the result is known. The
    # winner's curse comes from taking the best of many attempts, and there are
    # no attempts here.
    #
    # 14 days at a weekly cadence is the first window that postdates the
    # promotion entirely. At 7 the monitor window still holds the holdout the
    # challenger was selected on, which would judge it on its own exam.
    #
    # None disables it, which is the behaviour every published number was
    # produced under.
    probation_days: int | None = None

    experiment_name: str = "drift-loop-synthetic"
    registered_model_name: str = "pm25-ridge"


# What every monitored city and the live schedule run with, on top of the bare
# LoopConfig above: the Ridge penalty chosen at each fit (D5) and the second,
# model-independent retrain trigger at its cautious setting (D1). Both were
# measured first and adopted on 2026-11-10; `scripts/rebaseline.py` is the
# replay that compared the two configurations city by city.
SHIPPED: dict = {"tune_alpha": True, "skill_floor": -0.5}

# The loop as it first shipped: the library-default penalty and the ratio as the
# only retrain trigger. The ablation and the five mechanism sweeps were measured
# against this loop and pin it, so re-running one reproduces its own published
# table instead of quietly answering a different question.
FIRST_SHIPPED: dict = {"tune_alpha": False, "skill_floor": None}


# How far ahead the model predicts. At 7 the weather features are the forecast
# for the target hour *as it was issued seven days earlier*, so the model is a
# real forecaster and inherits the weather forecast's own error. At 0 it reads
# analysed weather for the target hour instead, which makes it a same-hour
# estimate rather than a forecast.
#
# Open-Meteo publishes previous model runs only out to day 7, so 7 is the
# ceiling, not an arbitrary choice.
FORECAST_LEAD_DAYS = 7


@dataclass(frozen=True)
class OpenMeteoConfig:
    """Location, span, and forecast lead for the real-data source.

    Kraków sits in a basin and burns coal for winter heating, so PM2.5 is low and
    calm in summer and spikes under cold, still, inversion conditions once the
    heating season starts -- a genuine, narratable regime shift for a
    summer-trained model to decay through.

    Two Open-Meteo endpoints are fetched separately and joined on time. The
    target is always *observed* PM2.5 from the air-quality API. The features come
    from the archived forecast runs when ``forecast_lead_days`` is set, and from
    the ERA5 analysis when it is 0.
    """

    name: str = "Kraków"
    country: str = "PL"
    latitude: float = 50.0647
    longitude: float = 19.9450
    origin: pd.Timestamp = pd.Timestamp("2025-05-01")
    # Runs to within a fortnight of the present, like every other city. It used
    # to stop at 2026-02-01, just past the winter peak, which left the page's
    # European city half a year out of date next to the rest.
    horizon: pd.Timestamp = pd.Timestamp("2026-07-15")
    timezone: str = "GMT"
    forecast_lead_days: int = FORECAST_LEAD_DAYS
    # Read only at lead 0. False takes the ERA5 analysis. True takes the forecast
    # archive's same-day series instead: the latest run for each hour, from the
    # same forecasting system as the lead-N features. A model trained on one
    # system and scored on the other would count the gap between the two systems
    # as forecast error.
    day0_from_forecast_archive: bool = False


# The monitored locations. Adding a city means adding a config here and a Profile
# below that carries it; everything downstream follows -- the site's map plots one
# marker per profile that has a `location`.
#
# Each span is chosen to contain a clean training season *and* the season that
# spoils it, because that is the regime shift the loop exists to catch.
KRAKOW = OpenMeteoConfig()

# Monsoon rain scrubs the air to a September minimum, then crop-residue burning
# and winter inversions take PM2.5 from ~42 to ~127 ug/m3. The most violent of
# the six by a wide margin.
DELHI = OpenMeteoConfig(
    name="Delhi",
    country="IN",
    latitude=28.6139,
    longitude=77.2090,
    origin=pd.Timestamp("2025-05-01"),
    horizon=pd.Timestamp("2026-07-15"),
)

# The counterexample, on the measurements rather than by design. LA reads as a
# summer-smog city, but hourly PM2.5 over 2025-26 peaks in November-December
# (~29 ug/m3) and bottoms out in June (~15): mildly winter-bad, and a ~1.9x
# swing against Delhi's 3x and Krakow's 5x. Its span covers a full annual cycle,
# so the loop is watched through the world drifting up and back down again.
LOS_ANGELES = OpenMeteoConfig(
    name="Los Angeles",
    country="US",
    latitude=34.0522,
    longitude=-118.2437,
    origin=pd.Timestamp("2025-09-01"),
    horizon=pd.Timestamp("2026-07-20"),
)

# --- Southern hemisphere -----------------------------------------------------
#
# The three above all peak in northern winter, which leaves open whether the
# loop's thresholds encode a calendar. These three peak in June-August, when
# Krakow and Delhi are at their cleanest, and run on identical settings. Each
# was chosen on the measurements: eighteen candidate cities were fetched and
# ranked by their PM2.5 swing first.

# Krakow's twin, six months out of phase: a basin that traps winter inversions.
# The widest swing of every city measured, ~18 ug/m3 in December to ~94 in June
# (5.1x), and so the strongest evidence that detection reads the world rather
# than the date.
SANTIAGO = OpenMeteoConfig(
    name="Santiago",
    country="CL",
    latitude=-33.4489,
    longitude=-70.6693,
    origin=pd.Timestamp("2025-10-15"),
    horizon=pd.Timestamp("2026-07-15"),
)

# Highveld winter: cold, still nights trap domestic coal and wood smoke under an
# inversion. ~23 ug/m3 in January to ~84 in July, a 3.6x swing.
JOHANNESBURG = OpenMeteoConfig(
    name="Johannesburg",
    country="ZA",
    latitude=-26.2041,
    longitude=28.0473,
    origin=pd.Timestamp("2025-11-01"),
    horizon=pd.Timestamp("2026-07-15"),
)

# Winter wood-heater smoke. Sydney is the obvious Australian candidate and its
# PM2.5 is flat (1.5x); Melbourne swings 3.1x, but between ~5 and ~15 ug/m3, so
# the drift is real in ratio while the air stays near the WHO guideline
# throughout: a clean city whose model still goes stale.
MELBOURNE = OpenMeteoConfig(
    name="Melbourne",
    country="AU",
    latitude=-37.8136,
    longitude=144.9631,
    origin=pd.Timestamp("2025-09-01"),
    horizon=pd.Timestamp("2026-07-15"),
)


@dataclass(frozen=True)
class ReplayWindows:
    """Which slice bootstraps the champion, and the weekly replay that follows it.

    Per city, because the seasons do not line up: Krakow and Delhi train on
    clean summer air and walk into winter, while Los Angeles has no comparable
    season and is replayed across a full year instead.

    ``first_run`` must sit at least ``monitor_days`` after
    ``champion_train_end``, or run 0 scores the bootstrap champion on its own
    training data. Asserted for every shipped profile in tests/test_loop.py.
    """

    champion_train_start: pd.Timestamp
    champion_train_end: pd.Timestamp
    first_run: pd.Timestamp
    last_run: pd.Timestamp
    step_days: int = 7


@dataclass(frozen=True)
class Profile:
    """A self-contained run target: which loop config, which MLflow backend file,
    and which run-metadata file the dashboard reads. Each data source gets its own
    backend file so they can be reset and browsed independently."""

    key: str
    label: str
    loop: LoopConfig
    db_filename: str
    meta_filename: str
    # Where this profile's data comes from, if anywhere. Drives the published
    # map: a profile with a location gets a marker. `scheduled` is None because
    # it reads the same Kraków source as `openmeteo` and would stack two markers
    # on one point; it is a mode, not a place.
    location: OpenMeteoConfig | None = None
    # How to replay this city's history. Set for the historical city profiles;
    # None for the synthetic world and for the live loop, which advances one
    # real cycle at a time rather than replaying a fixed span.
    replay: ReplayWindows | None = None


# Ordered lead-with-the-real-data first; the dashboard sidebar and the published
# site both follow this order.
PROFILES: dict[str, Profile] = {
    "openmeteo": Profile(
        key="openmeteo",
        label="Kraków",
        loop=LoopConfig(
            experiment_name="drift-loop-openmeteo",
            registered_model_name="pm25-ridge-krakow",
            **SHIPPED,
        ),
        db_filename="mlflow_openmeteo.db",
        meta_filename="run_meta_openmeteo.json",
        location=KRAKOW,
        # Train on clean summer air, walk into the heating season, then keep
        # going out the other side: a full annual cycle, so the loop is watched
        # through the world getting worse *and* recovering.
        replay=ReplayWindows(
            champion_train_start=pd.Timestamp("2025-06-01"),
            champion_train_end=pd.Timestamp("2025-08-01"),
            first_run=pd.Timestamp("2025-08-15"),
            last_run=pd.Timestamp("2026-07-10"),
        ),
    ),
    "openmeteo_delhi": Profile(
        key="openmeteo_delhi",
        label="Delhi",
        loop=LoopConfig(
            experiment_name="drift-loop-openmeteo-delhi",
            registered_model_name="pm25-ridge-delhi",
            **SHIPPED,
        ),
        db_filename="mlflow_openmeteo_delhi.db",
        meta_filename="run_meta_openmeteo_delhi.json",
        location=DELHI,
        # Train on the monsoon-scrubbed minimum, walk into the burning season,
        # then on through the following monsoon as the air clears again.
        replay=ReplayWindows(
            champion_train_start=pd.Timestamp("2025-07-15"),
            champion_train_end=pd.Timestamp("2025-09-30"),
            first_run=pd.Timestamp("2025-10-17"),
            last_run=pd.Timestamp("2026-07-10"),
        ),
    ),
    "openmeteo_la": Profile(
        key="openmeteo_la",
        label="Los Angeles",
        loop=LoopConfig(
            experiment_name="drift-loop-openmeteo-la",
            registered_model_name="pm25-ridge-la",
            **SHIPPED,
        ),
        db_filename="mlflow_openmeteo_la.db",
        meta_filename="run_meta_openmeteo_la.json",
        location=LOS_ANGELES,
        # A full annual cycle rather than one season: the world drifts up into
        # the mild winter peak and back down again.
        replay=ReplayWindows(
            champion_train_start=pd.Timestamp("2025-09-01"),
            champion_train_end=pd.Timestamp("2025-10-25"),
            first_run=pd.Timestamp("2025-11-12"),
            last_run=pd.Timestamp("2026-07-15"),
        ),
    ),
    "openmeteo_santiago": Profile(
        key="openmeteo_santiago",
        label="Santiago",
        loop=LoopConfig(
            experiment_name="drift-loop-openmeteo-santiago",
            registered_model_name="pm25-ridge-santiago",
            **SHIPPED,
        ),
        db_filename="mlflow_openmeteo_santiago.db",
        meta_filename="run_meta_openmeteo_santiago.json",
        location=SANTIAGO,
        # Train on the southern summer minimum, replay into the winter inversion.
        # The same shape as Krakow's replay, on the opposite half of the year.
        replay=ReplayWindows(
            champion_train_start=pd.Timestamp("2025-11-15"),
            champion_train_end=pd.Timestamp("2026-02-01"),
            first_run=pd.Timestamp("2026-02-17"),
            last_run=pd.Timestamp("2026-07-10"),
        ),
    ),
    "openmeteo_joburg": Profile(
        key="openmeteo_joburg",
        label="Johannesburg",
        loop=LoopConfig(
            experiment_name="drift-loop-openmeteo-joburg",
            registered_model_name="pm25-ridge-joburg",
            **SHIPPED,
        ),
        db_filename="mlflow_openmeteo_joburg.db",
        meta_filename="run_meta_openmeteo_joburg.json",
        location=JOHANNESBURG,
        replay=ReplayWindows(
            champion_train_start=pd.Timestamp("2025-12-01"),
            champion_train_end=pd.Timestamp("2026-02-15"),
            first_run=pd.Timestamp("2026-03-04"),
            last_run=pd.Timestamp("2026-07-10"),
        ),
    ),
    "openmeteo_melbourne": Profile(
        key="openmeteo_melbourne",
        label="Melbourne",
        loop=LoopConfig(
            experiment_name="drift-loop-openmeteo-melbourne",
            registered_model_name="pm25-ridge-melbourne",
            **SHIPPED,
        ),
        db_filename="mlflow_openmeteo_melbourne.db",
        meta_filename="run_meta_openmeteo_melbourne.json",
        location=MELBOURNE,
        # A longer replay than the other two: the swing is real but narrow, so the
        # loop is watched over ~30 weekly runs rather than ~20.
        replay=ReplayWindows(
            champion_train_start=pd.Timestamp("2025-09-15"),
            champion_train_end=pd.Timestamp("2025-12-01"),
            first_run=pd.Timestamp("2025-12-17"),
            last_run=pd.Timestamp("2026-07-10"),
        ),
    ),
    "synthetic": Profile(
        key="synthetic",
        label="Synthetic",
        loop=LoopConfig(),
        db_filename="mlflow.db",
        meta_filename="run_meta.json",
    ),
    # The live loop. Filled one cycle at a time by the scheduled job
    # (scripts/run_scheduled.py), against a backend that persists between runs.
    "scheduled": Profile(
        key="scheduled",
        label="Live schedule",
        loop=LoopConfig(
            experiment_name="drift-loop-scheduled",
            registered_model_name="pm25-ridge-scheduled",
            **SHIPPED,
        ),
        db_filename="mlflow_scheduled.db",
        meta_filename="run_meta_scheduled.json",
    ),
}

# Short CLI names for the city profiles -> profile key, in dashboard order. One
# source of truth so `run_openmeteo.py --city` and the Streamlit "generate it
# now" button can't drift apart.
CITY_CLI_NAMES: dict[str, str] = {
    "krakow": "openmeteo",
    "delhi": "openmeteo_delhi",
    "la": "openmeteo_la",
    "santiago": "openmeteo_santiago",
    "joburg": "openmeteo_joburg",
    "melbourne": "openmeteo_melbourne",
}
