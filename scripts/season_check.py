"""Does the test bed drift, or only change season?

    python scripts/season_check.py [--jobs 8]

Each first model is fitted on 8 to 11 clean weeks and never sees the dirty season it runs
into. If that is why it fails, a model fitted on May to mid-July 2025 and left alone should
work again in May to mid-July 2026. If the world changed for good, it should still fail then,
and a model refitted every week should beat it.

The criterion was written down in the sibling project mldrift-eval before its run there on
2026-12-27, and this is that check with this repository's own fitting code:

- premise: from November to February the weekly refit's RMSE is at least 5% lower in at
  least 8 of 11 cities, or nothing below is read;
- season: from May 2026 it is no more than 2% lower in at least 8;
- lasting change: from May 2026 it is still at least 5% lower in at least 8;
- otherwise unclear.

It is a direction check on data already published on, not a registered test. It covers the
11 cities cached from 2025-05-01 to 2026-07-15, one returning season of ten weeks, and
refits with no alarm and no exam. Writes outputs/correction/season.json.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

sys.path[:0] = [str(Path(__file__).resolve().parent)]

import calendar_baseline as cal  # noqa: E402

from driftloop.config import SHIPPED, LoopConfig  # noqa: E402
from driftloop.loop import fit_for  # noqa: E402
from driftloop.model import rmse  # noqa: E402

OUTPUTS = Path(__file__).resolve().parents[1] / "outputs" / "correction"
DAY = pd.Timedelta(1, unit="D")
START, SEASON_END = pd.Timestamp("2025-05-01"), pd.Timestamp("2025-07-16")
END = pd.Timestamp("2026-07-16")
PARTS = {"away": (pd.Timestamp("2025-11-01"), pd.Timestamp("2026-03-01")),
         "returned": (pd.Timestamp("2026-05-01"), END)}
PREMISE, SEASON, CHANGE, NEEDED = 5.0, 2.0, 5.0, 8


def starts() -> list[pd.Timestamp]:
    """The start of every whole week inside the two parts, the last ending at ``END``."""
    weeks = [END - 7 * DAY * k for k in range(1, 60)]
    return sorted(w for w in weeks if any(lo <= w < hi for lo, hi in PARTS.values()))


def city(args: tuple) -> tuple[str, dict]:
    name, source = args
    cfg = LoopConfig(**SHIPPED)
    old = fit_for(source.get_data(START, SEASON_END), cfg).pipeline
    out = {}
    for part, (lo, hi) in PARTS.items():
        rows = []
        for week in (w for w in starts() if lo <= w < hi):
            hours = source.get_data(week, week + 7 * DAY)
            recent = source.get_data(week - 187 * DAY, week - 7 * DAY)
            new = fit_for(recent, cfg).pipeline
            rows.append((len(hours), rmse(old, hours) ** 2, rmse(new, hours) ** 2))
        hours, was, now = np.array(rows).T
        last_year, refit = (float(np.sqrt(np.average(v, weights=hours))) for v in (was, now))
        out[part] = {"weeks": len(rows), "last_year": last_year, "refit": refit,
                     "refit_lower_pct": 100 * (1 - refit / last_year)}
    return name, out


def read(cities: dict[str, dict]) -> dict:
    away = [c["away"]["refit_lower_pct"] for c in cities.values()]
    back = [c["returned"]["refit_lower_pct"] for c in cities.values()]
    premise = sum(v >= PREMISE for v in away)
    season, change = sum(v <= SEASON for v in back), sum(v >= CHANGE for v in back)
    call = ("premise failed" if premise < NEEDED else "season" if season >= NEEDED
            else "lasting change" if change >= NEEDED else "unclear")
    return {"cities": len(cities), "needed": NEEDED, "premise": premise, "season": season,
            "change": change, "call": call, "median_away": float(np.median(away)),
            "median_returned": float(np.median(back))}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--jobs", type=int, default=8)
    jobs = parser.parse_args().jobs
    work = []
    for _, profile, source, _ in cal.units():
        stamps = source.timeline()["timestamp"]
        if stamps.iloc[0] <= START and stamps.iloc[-1] >= END - DAY:
            work.append((profile.label, source))
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        cities = dict(pool.map(city, work))
    record = {"reading": read(cities), "cities": cities}
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    (OUTPUTS / "season.json").write_text(json.dumps(record, indent=1) + "\n",
                                         encoding="utf-8", newline="\n")
    print(json.dumps(record["reading"], indent=1))
    for name, c in cities.items():
        print(f"{name:13s}", *(f"{p} {c[p]['refit_lower_pct']:+7.1f}% ({c[p]['weeks']})" for p in PARTS))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
