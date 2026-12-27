"""The predictor: a Ridge on six weather variables and the hour of day.

Chosen for legibility rather than accuracy. Its coefficients are readable in
physical units, which is what lets `retrospect` rebuild any registered version
from the registry alone and score it on windows it never served. A more
flexible model would absorb part of the drift into its own fit and leave less
of it visible.

The feature list for training is read from `config.FEATURES`; nothing hardcodes
the count. A fitted model is scored on its own `feature_names_in_` instead
(`fitted_features`), because a registered model outlives the list it was
trained with: the scheduled champion predates the 2026-08-01 widening, and
handing it today's list broke the weekly Action for six Mondays.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from driftloop.config import FEATURES, TARGET

# Ridge ships. gbm exists only for the ablation in scripts/ablate_model.py.
RIDGE = "ridge"
GBM = "gbm"

# The shipped Ridge penalty, and the subject of DECISIONS D5: a library default
# that no sweep on this data agrees with. Named rather than repeated, so the loop
# and the sweeps cannot drift apart on what "the default" was.
DEFAULT_ALPHA = 1.0
# The tail of every training window that scores the baseline.
VAL_FRACTION = 0.2


@dataclass
class TrainedModel:
    pipeline: Pipeline
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    n_rows: int
    # RMSE on a chronological tail the model did not fit. This is the number
    # performance drift is measured against later.
    baseline_rmse: float
    # The Ridge penalty this model was fitted at, recorded because it stopped
    # being a constant when `LoopConfig.tune_alpha` was added: a champion that
    # chose its own penalty has to be able to say which one. NaN for a model
    # class that has no such thing.
    alpha: float = 1.0


def build_pipeline(
    alpha: float = 1.0, kind: str = RIDGE, params: dict | None = None
) -> Pipeline:
    """The champion, or the gradient-boosted stand-in used to interrogate it.

    ``gbm`` is not a shipping candidate. It exists to separate two readings of
    the retraining results: that the world moved, or that a near-linear model
    misspecifies seasonal structure and refitting papers over it. Telling them
    apart needs a challenger flexible enough to absorb the nonlinearity. See
    ``scripts/ablate_model.py``.

    No scaler on the tree: it splits on thresholds, so monotone rescaling
    changes nothing it can learn, and keeping the step would imply otherwise.

    ``params`` overrides the estimator's hyper-parameters, and is how a tuned
    arm is built. For the Ridge it carries ``alpha``; for the tree, whatever
    ``benchmark.tune_gbm`` selected. Both default to the shipped settings, so a
    caller that passes nothing gets exactly the model that produced every
    published number.
    """
    params = dict(params or {})
    if kind == GBM:
        # early_stopping off on purpose. Its automatic form holds out a random
        # slice, which on autocorrelated hourly data is a validation set the
        # model has effectively seen, so it would stop on a leaked signal. The
        # iteration count is a tuned parameter instead.
        return Pipeline([(
            "gbm",
            HistGradientBoostingRegressor(random_state=0, early_stopping=False, **params),
        )])
    if kind != RIDGE:
        raise ValueError(f"unknown model kind: {kind!r}")
    return Pipeline([
        ("scale", StandardScaler()),
        ("ridge", Ridge(alpha=params.pop("alpha", alpha), **params)),
    ])


def is_linear(pipeline: Pipeline) -> bool:
    """Whether this pipeline can be serialised as slopes and an intercept.

    The registry stores linear models as nine numbers, which is what lets
    ``retrospect`` score any version without unpickling it. A tree cannot be
    written down that way, so callers check rather than discovering it through
    an AttributeError further down.
    """
    return "ridge" in pipeline.named_steps


def fitted_features(model: Pipeline) -> list[str]:
    """The columns ``model`` was fit on, in the order it was fit.

    A registered model outlives the feature list it was trained with. `b1a15b8`
    widened `FEATURES` from three columns to eight on 2026-08-01; the scheduled
    champion had been fit on the three, every scoring helper handed it all
    eight, and scikit-learn refused. The weekly Action failed on exactly that
    every Monday from 2026-08-03. A fitted estimator records its columns in
    ``feature_names_in_``, so the model says what it needs and the frame is cut
    to that. An old champion keeps serving until the loop promotes a challenger
    trained on today's list, which is the loop doing its job rather than a
    migration.

    Falls back to `FEATURES` for an estimator fit on a bare array, which records
    no names.
    """
    names = getattr(model, "feature_names_in_", None)
    return [str(n) for n in names] if names is not None else list(FEATURES)


def _labelled(df: pd.DataFrame) -> pd.DataFrame:
    """The rows whose target is known.

    Both sources already drop incomplete rows, so this changes no replay. Without
    it one missing hour from a new source turns a window's error into NaN, NaN is
    never above a threshold, and the retrain alarm goes quiet without a word.
    """
    return df[df[TARGET].notna()]


def rmse(model: Pipeline, df: pd.DataFrame) -> float:
    df = _labelled(df)
    if df.empty:
        return float("nan")
    pred = model.predict(df[fitted_features(model)])
    return float(np.sqrt(np.mean((df[TARGET].to_numpy() - pred) ** 2)))


def squared_errors(model: Pipeline, df: pd.DataFrame) -> np.ndarray:
    """Per-row squared error on a window, in the order the rows arrive.

    The raw material an interval on RMSE has to be built from. An RMSE is one
    number and cannot be resampled; the errors underneath it can, and keeping
    them in time order is what lets the resampling redraw contiguous blocks.
    """
    if df.empty:
        return np.empty(0, dtype=float)
    return (df[TARGET].to_numpy(dtype=float) - model.predict(df[fitted_features(model)])) ** 2


def error_metrics(model: Pipeline, df: pd.DataFrame) -> dict[str, float]:
    """RMSE, MAE, R^2 and the row count for one window, over its labelled rows."""
    df = _labelled(df)
    if df.empty:
        return {"rmse": float("nan"), "mae": float("nan"), "r2": float("nan"), "n": 0}
    actual = df[TARGET].to_numpy()
    pred = model.predict(df[fitted_features(model)])
    return {
        "rmse": float(np.sqrt(np.mean((actual - pred) ** 2))),
        "mae": float(mean_absolute_error(actual, pred)),
        "r2": float(r2_score(actual, pred)),
        "n": int(len(df)),
    }


def predictions_frame(model: Pipeline, df: pd.DataFrame) -> pd.DataFrame:
    """timestamp | actual | predicted | residual, for the monitoring panels."""
    pred = model.predict(df[fitted_features(model)])
    return pd.DataFrame(
        {
            "timestamp": df["timestamp"].to_numpy(),
            "actual": df[TARGET].to_numpy(),
            "predicted": pred,
            "residual": df[TARGET].to_numpy() - pred,
        }
    )


def effective_coefficients(pipeline: Pipeline) -> dict[str, float]:
    """The linear model's coefficients in the original feature units.

    The pipeline standardises before the Ridge, so ``ridge.coef_`` is in z-score
    units. Folding the scaler back in gives the slope per real unit (per degree,
    per m/s, per %RH), which is both what makes concept drift readable across
    versions and what the registry stores per version.
    """
    scaler: StandardScaler = pipeline.named_steps["scale"]
    ridge: Ridge = pipeline.named_steps["ridge"]
    coefs = ridge.coef_ / scaler.scale_
    intercept = float(ridge.intercept_ - np.sum(ridge.coef_ * scaler.mean_ / scaler.scale_))
    names = fitted_features(pipeline)
    out = {feature: float(c) for feature, c in zip(names, coefs, strict=True)}
    out["intercept"] = intercept
    return out


def train(
    df: pd.DataFrame,
    alpha: float = 1.0,
    val_fraction: float = VAL_FRACTION,
    kind: str = RIDGE,
    params: dict | None = None,
    baseline_alpha: float | None = None,
) -> TrainedModel:
    """Fit on a training window and record an honest baseline RMSE.

    The baseline comes from a chronological tail split (not a random split):
    the model is scored on data that comes *after* what it fit, which is the
    same shape as how it will be scored in production.

    ``baseline_alpha`` is the penalty of the model that scores the tail, when it
    differs from the one that serves. ``loop.fit_for`` passes the penalty tuned
    on the rows before the tail, so the tail has no say in the number it gives.
    """
    if len(df) < 50:
        raise ValueError(f"not enough rows to train: {len(df)}")

    split = int(len(df) * (1 - val_fraction))
    fit_df, val_df = df.iloc[:split], df.iloc[split:]

    warmup_alpha = alpha if baseline_alpha is None else baseline_alpha
    warmup = build_pipeline(warmup_alpha, kind, params).fit(fit_df[FEATURES], fit_df[TARGET])
    baseline = rmse(warmup, val_df)

    # Refit on the full window so the deployed model uses all available data.
    final = build_pipeline(alpha, kind, params).fit(df[FEATURES], df[TARGET])

    return TrainedModel(
        pipeline=final,
        train_start=df["timestamp"].iloc[0],
        train_end=df["timestamp"].iloc[-1],
        n_rows=len(df),
        baseline_rmse=baseline,
        alpha=float(alpha) if kind == RIDGE else float("nan"),
    )
