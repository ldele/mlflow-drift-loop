"""Does each alarm respond to its own cause, and only to it?

Only a simulated city can say, because there the cause is set. Two dials, turned one at a
time: ``feature_shift`` changes the weather (covariate drift), ``drift_strength`` changes how
weather becomes pollution (concept drift). Expected:

    feature_shift  -> the weather alarm's index (PSI) climbs, the error ratio stays flat
    drift_strength -> the error ratio climbs, the index stays flat

Two dials rather than one, because changing only the relationship cannot move a statistic
computed on the weather, so one dial could not tell the two alarms apart.

What one setting is: a model fitted as the loop fits its models, on the first three months,
then read by the loop's alarms on one 14-day window a month after the change. No weekly
replay, no retraining and no exam. Every setting is repeated on ``SEEDS`` simulated years
that differ only in their random weather and noise.

What it cannot show: pollution here really is a linear function of the weather, as the model
assumes, so weather outside the training range costs it nothing. In a real city it can.

    python scripts/sweep_knobs.py      # offline, without MLflow, under a minute

Writes outputs/sweep.csv: per dial and level, the median over the simulated years, their
range, and the share of years in which each alarm fires.
"""

from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"

import pandas as pd  # noqa: E402

from driftloop.config import DRIFT_FEATURES, SHIPPED, LoopConfig, SyntheticConfig  # noqa: E402
from driftloop.data import SyntheticSource  # noqa: E402
from driftloop.drift import compute_data_drift, compute_perf_drift  # noqa: E402
from driftloop.loop import fit_for  # noqa: E402
from driftloop.model import rmse  # noqa: E402
from driftloop.retrospect import climatology_skill  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = REPO_ROOT / "outputs"

TRAIN_START = pd.Timestamp("2025-04-01")
TRAIN_END = pd.Timestamp("2025-07-01")
# A monitor window well past the drift date so the ramp is fully applied.
MONITOR_START = pd.Timestamp("2025-10-15")
MONITOR_END = pd.Timestamp("2025-10-29")

DIALS = ("feature_shift", "drift_strength")
LEVELS = [0.0, 0.25, 0.5, 1.0, 1.5, 2.0]
SEEDS = range(7, 27)     # twenty simulated years; 7 is the one published until 2026-12-27


def measure(drift_strength: float, feature_shift: float, cfg: LoopConfig, seed: int = 7) -> dict:
    """What each alarm reads, and whether it fires, for one setting of one simulated year."""
    source = SyntheticSource(SyntheticConfig(
        drift_strength=drift_strength, feature_shift=feature_shift, seed=seed))
    train_df = source.get_data(TRAIN_START, TRAIN_END)
    monitor_df = source.get_data(MONITOR_START, MONITOR_END)

    champion = fit_for(train_df, cfg)
    error = rmse(champion.pipeline, monitor_df)
    index = compute_data_drift(train_df, monitor_df, DRIFT_FEATURES).max_psi
    ratio = compute_perf_drift(champion.baseline_rmse, error, cfg.perf_drift_threshold).ratio
    skill = climatology_skill(source, monitor_df, MONITOR_START, source.forecast_lead_days, error)
    return {
        "max_psi": index, "perf_drift_ratio": ratio, "skill": skill,
        "psi_fires": index > cfg.psi_threshold,
        "ratio_fires": ratio > cfg.perf_drift_threshold,
        "skill_fires": cfg.skill_floor is not None and skill < cfg.skill_floor,
    }


def one_year(seed: int) -> list[dict]:
    """Every setting of one simulated year, each reading also relative to its dial at zero."""
    cfg = LoopConfig(**SHIPPED)
    rows = []
    for dial in DIALS:
        for level in LEVELS:
            setting = {name: level if name == dial else 0.0 for name in DIALS}
            rows.append({"sweep": dial, "level": level, "seed": seed, **measure(**setting, cfg=cfg, seed=seed)})
            zero = rows[-1 - LEVELS.index(level)]
            rows[-1]["psi_rel"] = rows[-1]["max_psi"] / zero["max_psi"]
            rows[-1]["perf_rel"] = rows[-1]["perf_drift_ratio"] / zero["perf_drift_ratio"]
    return rows


def summarise(rows: list[dict]) -> pd.DataFrame:
    """One line per dial and level: medians, the lowest and highest year, and firing shares."""
    out = []
    for (dial, level), group in pd.DataFrame(rows).groupby(["sweep", "level"], sort=False):
        line = {"sweep": dial, "level": level, "years": len(group)}
        for name in ("max_psi", "perf_drift_ratio", "skill", "psi_rel", "perf_rel"):
            line[name] = group[name].median()
            line[f"{name}_lo"], line[f"{name}_hi"] = group[name].min(), group[name].max()
        for name in ("psi_fires", "ratio_fires", "skill_fires"):
            line[name] = group[name].mean()
        out.append(line)
    return pd.DataFrame(out)


def main() -> None:
    with ProcessPoolExecutor(max_workers=8) as pool:
        rows = [row for year in pool.map(one_year, SEEDS) for row in year]
    df = summarise(rows)
    OUTPUTS.mkdir(exist_ok=True)
    out = OUTPUTS / "sweep.csv"
    df.to_csv(out, index=False, float_format="%.4f", lineterminator="\n")
    for dial, group in df.groupby("sweep", sort=False):
        print(f"\n--- {dial} (the other dial at 0), {len(SEEDS)} simulated years ---")
        print(group.drop(columns=["sweep", "years"]).to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
