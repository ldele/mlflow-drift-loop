"""What a city's data looks like before any model is fitted to it.

Descriptions only: no interval, no test, nothing here is a result. The site's data section
is filled from this at every build, so it describes the rows the replay really read.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from driftloop.config import DRIFT_FEATURES, TARGET, TIMESTAMP

HOUR = np.timedelta64(1, "h")


def describe(frame: pd.DataFrame, train_end: pd.Timestamp, guideline: float) -> dict:
    """One city, from the first hour its first model trained on to its last weekly run.

    ``guideline`` is the daily mean the share of days is counted over. ``outside`` is the
    share of the hours after training whose temperature the training period never reached.
    """
    stamps = pd.to_datetime(frame[TIMESTAMP])
    pm25 = frame[TARGET]
    train = stamps < train_end
    if not train.any() or train.all():
        raise ValueError(f"{train_end} does not split the data into training and later hours")
    daily = pm25.groupby(stamps.dt.normalize()).mean()
    weekly = pm25.groupby((stamps - stamps.min()).dt.days // 7).mean()
    span = int((stamps.max() - stamps.min()).to_numpy() / HOUR) + 1
    seen = frame.loc[train, "temperature"]
    later = frame.loc[~train, "temperature"]
    over = daily > guideline
    return {
        "hours": len(frame),
        "missing": span - int(stamps.nunique()),
        "repeated": int(stamps.duplicated().sum()),
        "start": f"{stamps.min():%Y-%m-%d}",
        "end": f"{stamps.max():%Y-%m-%d}",
        "median": round(float(pm25.median()), 1),
        "p95": round(float(pm25.quantile(0.95)), 1),
        "max": round(float(pm25.max()), 1),
        "train_mean": round(float(pm25[train].mean()), 1),
        "after_mean": round(float(pm25[~train].mean()), 1),
        "days_over_train": round(100 * float(over[over.index < train_end].mean())),
        "days_over_after": round(100 * float(over[over.index >= train_end].mean())),
        "outside": round(100 * float(((later < seen.min()) | (later > seen.max())).mean())),
        "week_to_week": round(float(weekly.autocorr(1)), 2),
        # Spearman: the direction and strength of a relation, whatever its shape.
        "relation": {
            f: [round(float(frame.loc[part, f].corr(pm25[part], method="spearman")), 2)
                for part in (train, ~train)]
            for f in DRIFT_FEATURES
        },
        "daily": {"date": [f"{d:%Y-%m-%d}" for d in daily.index],
                  "pm25": [round(float(v), 1) for v in daily]},
    }
