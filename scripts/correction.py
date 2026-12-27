"""What the 2026-12-27 corrections change, on the fifteen cities, from committed data.

    python scripts/correction.py [--jobs 8]

A description of data already published on, not a registered test: it scores no
prediction and changes no published figure. Beside every city's published premium it puts
the same statistic on the weeks each model really served (``driftloop.served``), the error
avoided over every hour, the alternatives a refit has to beat, and what each fix does.

In order:

1. The control. The in-memory replay has to serve the same version every week as the
   committed replay (outputs/split/weeks.csv) at the same error, in all fifteen cities, or
   nothing is written. "The same" is that file's own ``slack``: what six-decimal
   coefficient tags can move a week's squared error by.
2. Each city's readings, with the loop as it ships.
3. The same with ``baseline_tunes_apart`` on.
4. The exam's promise against what winners delivered, on the weeks they served.
5. The processor time of every fit, for the loop and for a weekly calendar.
6. How often the project's 95% interval would clear zero with nothing there, on made-up
   series as long and as correlated as each city's.

Writes outputs/correction/weeks.csv, promotions.csv and summary.json.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

# One thread per process: the cities already run side by side, and a fit's processor
# seconds should not depend on how many cores the algebra library helped itself to.
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

sys.path[:0] = [str(Path(__file__).resolve().parent)]

import calendar_baseline as cal  # noqa: E402

from driftloop import served, stats  # noqa: E402
from driftloop.retrospect import GATE_LONG_WEEKS  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = REPO_ROOT / "outputs" / "correction"
SIMULATIONS, RESAMPLES = 1_000, 500
# Intervals tried on series with nothing in them: (name, block in weeks or None for the
# project's default, percent coverage claimed). The first is the one the project publishes.
INTERVALS = (("published", None, 95), ("blocks_8", 8, 95), ("level_99", None, 99),
             ("blocks_8_level_99", 8, 99))
SIMULATION_SEED = 20261227
# (X, Y): positive means X forecast better than Y.
PAIRS = {"loop_vs_frozen": ("served", "frozen"), "refit_vs_loop": ("refit", "served"),
         "refit_vs_frozen": ("refit", "frozen"),
         "recalibrated_vs_frozen": ("recalibrated", "frozen"),
         "refit_vs_recalibrated": ("refit", "recalibrated"),
         "loop_vs_profile": ("served", "profile"), "refit_vs_profile": ("refit", "profile")}


def interval(x: np.ndarray, y: np.ndarray, statistic) -> dict:
    found = stats.block_bootstrap((x, y), statistic)
    reading = "better" if found.lo > 0 else "worse" if found.hi < 0 else "not shown"
    return {"point": found.point, "lo": found.lo, "hi": found.hi, "n": found.n,
            "reading": reading}


def readings(weeks: pd.DataFrame) -> dict:
    """The premium on served weeks, then every pair over all weeks after the first, when no
    scheme had retrained yet."""
    acted = weeks[weeks["version"] != 1]
    after = weeks.iloc[1:]
    out = {"weeks": len(weeks), "acted_weeks": len(acted),
           "premium": interval(np.sqrt(acted["served"].to_numpy()),
                               np.sqrt(acted["frozen"].to_numpy()), stats.pct_improvement_paired),
           "rmse": {k: float(np.sqrt(np.average(weeks[k], weights=weeks["hours"])))
                    for k in ("served", "frozen", "refit", "recalibrated", "profile")}}
    for name, (x, y) in PAIRS.items():
        a, b = after[x].to_numpy(), after[y].to_numpy()
        out[name] = {"median_week": interval(np.sqrt(a), np.sqrt(b), stats.pct_improvement_paired),
                     "all_hours": interval(a, b, served.pooled_improvement)}
    return out


def agrees(weeks: pd.DataFrame, committed: pd.DataFrame) -> bool:
    if len(weeks) != len(committed) or list(weeks["version"]) != list(committed["version"]):
        return False
    gap = (weeks["served"] * weeks["hours"] - committed["A"]).abs()
    return bool((gap <= committed["slack"]).all())


def false_alarms(weeks: pd.DataFrame) -> dict:
    """Share of made-up series with no effect whose interval clears zero, per interval tried.

    Weekly log ratios from a first-order autoregression with this city's length and lag-one
    correlation, median zero. The correlation is estimated on a short series, which tends to
    come out low, so this is more likely to flatter the interval than to blame it.
    """
    acted = weeks[weeks["version"] != 1]
    log_ratio = 0.5 * np.log(acted["served"].to_numpy() / acted["frozen"].to_numpy())
    n, rho = len(log_ratio), stats.lag1_autocorrelation(log_ratio)
    rng = np.random.default_rng(SIMULATION_SEED)
    noise = rng.normal(size=(SIMULATIONS, n))
    made = np.empty_like(noise)
    made[:, 0] = noise[:, 0]
    for t in range(1, n):
        made[:, t] = rho * made[:, t - 1] + np.sqrt(1 - rho ** 2) * noise[:, t]
    rates, drawn = {}, {}
    for name, block, level in INTERVALS:
        block = min(block or stats.default_block_length(n), max(1, n // 2))
        if block not in drawn:
            index = stats._moving_blocks(n, block, rng, RESAMPLES)
            drawn[block] = np.array([np.median(row[index], axis=1) for row in made])
        tail = (100 - level) / 2
        lo, hi = np.percentile(drawn[block], [tail, 100 - tail], axis=1)
        rates[name] = float(np.mean((lo > 0) | (hi < 0)))
    return {"weeks": n, "lag1": float(rho), "rates": rates}


def stricter(weeks: pd.DataFrame) -> dict:
    """The premium on served weeks under every interval in ``INTERVALS``."""
    acted = weeks[weeks["version"] != 1]
    pair = tuple(np.sqrt(acted[k].to_numpy()) for k in ("served", "frozen"))
    out = {}
    for name, block, level in INTERVALS:
        block = min(block or stats.default_block_length(len(acted)), max(1, len(acted) // 2))
        found = stats.block_bootstrap(pair, stats.pct_improvement_paired, block=block,
                                      alpha=1 - level / 100)
        out[name] = {"point": found.point, "lo": found.lo, "hi": found.hi,
                     "reading": "better" if found.lo > 0 else "worse" if found.hi < 0
                     else "not shown"}
    return out


def city(args: tuple) -> dict:
    group, profile, source, committed = args
    cfg, plan = profile.loop, profile.replay
    found = served.replay(source, cfg, plan)
    weeks = served.weeks(source, cfg, found, plan.step_days)
    fixed_cfg = replace(cfg, baseline_tunes_apart=True)
    fixed = served.replay(source, fixed_cfg, plan)
    fixed_weeks = served.weeks(source, fixed_cfg, fixed, plan.step_days)
    per_fit = float(np.mean(found.fit_seconds))
    return {
        "city": profile.label, "group": group, "agrees": agrees(weeks, committed),
        "weeks": weeks.assign(city=profile.label),
        "promotions": [{"city": profile.label, **p}
                       for p in served.delivered(source, found, plan.step_days)],
        "readings": readings(weeks),
        "fixed": {"readings": readings(fixed_weeks)["premium"],
                  "retrains": sum(r.retrained for r in fixed.runs),
                  "promotions": sum(r.promoted is not None for r in fixed.runs),
                  "weeks_changed": int((~np.isclose(weeks["served"], fixed_weeks["served"])).sum())},
        "retrains": sum(r.retrained for r in found.runs),
        "promotions_count": sum(r.promoted is not None for r in found.runs),
        "seconds": {"per_fit": per_fit, "loop": float(sum(found.fit_seconds)),
                    "calendar": per_fit * (1 + len(found.runs))},
        "false_alarms": false_alarms(weeks), "intervals": stricter(weeks),
    }


def exam(promotions: pd.DataFrame) -> dict:
    out = {}
    for label, part in (("short", promotions[promotions["weeks_served"] < GATE_LONG_WEEKS]),
                        ("long", promotions[promotions["weeks_served"] >= GATE_LONG_WEEKS])):
        out[label] = {"n": len(part), "harmful": int((part["delivered_margin"] < 0).sum())}
        for column in ("exam_margin", "delivered_margin"):
            found = stats.block_bootstrap((100 * part[column].to_numpy(),), stats.mean_stat, block=1)
            out[label][column] = {"point": found.point, "lo": found.lo, "hi": found.hi}
    return out


def finite(value):
    """Plain JSON values, with an unbounded or undefined number written as null."""
    if isinstance(value, dict):
        return {k: finite(v) for k, v in value.items()}
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    return value


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--jobs", type=int, default=8)
    jobs = parser.parse_args().jobs

    split = pd.read_csv(REPO_ROOT / "outputs" / "split" / "weeks.csv")
    published = pd.read_csv(REPO_ROOT / "outputs" / "held_out" / "premium.csv").set_index("city")
    work = [(g, p, s, split[split["city"] == p.label].reset_index(drop=True))
            for g, p, s, _ in cal.units()]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        found = list(pool.map(city, work))

    failed = [f["city"] for f in found if not f["agrees"]]
    if failed:
        print(f"the in-memory replay does not reproduce {failed}: nothing written")
        return 1

    promotions = pd.DataFrame([p for f in found for p in f["promotions"]])
    cities = {}
    for f in found:
        was = published.loc[f["city"]]
        cities[f["city"]] = {
            "group": f["group"], "retrains": f["retrains"], "promotions": f["promotions_count"],
            "published": {"point": was["premium"], "lo": was["premium_lo"], "hi": was["premium_hi"],
                          "reading": {"pays": "better", "harms": "worse"}.get(
                              was["outcome"], "not shown")},
            **f["readings"], "baseline_fixed": f["fixed"], "seconds": f["seconds"],
            "false_alarms": f["false_alarms"], "intervals": f["intervals"]}

    def count(path: tuple, value: str) -> int:
        total = 0
        for c in cities.values():
            for key in path:
                c = c[key]
            total += c["reading"] == value
        return total

    six = {f["city"] for f in found if f["group"] == "six"}
    summary = {
        "cities": cities,
        "counts": {
            "published": {v: count(("published",), v) for v in ("better", "worse")},
            "premium": {v: count(("premium",), v) for v in ("better", "worse")},
            "reading_changed": sum(c["published"]["reading"] != c["premium"]["reading"]
                                   for c in cities.values()),
            "smaller": sum(c["premium"]["point"] < c["published"]["point"]
                           for c in cities.values()),
            "baseline_fixed_changed_reading": sum(
                c["premium"]["reading"] != c["baseline_fixed"]["readings"]["reading"]
                for c in cities.values()),
            **{f"{name}_{kind}": {v: count((name, kind), v) for v in ("better", "worse")}
               for name in PAIRS for kind in ("median_week", "all_hours")}},
        "exam": {"six": exam(promotions[promotions["city"].isin(six)]), "all": exam(promotions)},
        "seconds": {k: float(sum(c["seconds"][k] for c in cities.values()))
                    for k in ("loop", "calendar")},
        "seconds_per_fit": float(np.mean([c["seconds"]["per_fit"] for c in cities.values()])),
        "fits": {"loop": sum(1 + c["retrains"] for c in cities.values()),
                 "calendar": sum(1 + c["weeks"] for c in cities.values())},
        "false_alarms": {name: {
            "median_pct": 100 * float(np.median(rates)), "min_pct": 100 * min(rates),
            "max_pct": 100 * max(rates),
            "pays": sum(c["intervals"][name]["reading"] == "better" for c in cities.values()),
            "harms": sum(c["intervals"][name]["reading"] == "worse" for c in cities.values())}
            for name, _, _ in INTERVALS
            for rates in [[c["false_alarms"]["rates"][name] for c in cities.values()]]},
        "lower_rmse_than_loop": {k: sum(c["rmse"][k] < c["rmse"]["served"] for c in cities.values())
                                 for k in ("frozen", "refit", "recalibrated", "profile")},
    }
    summary = finite(summary)
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    pd.concat([f["weeks"] for f in found]).to_csv(
        OUTPUTS / "weeks.csv", index=False, float_format="%.4f", lineterminator="\n")
    promotions.to_csv(OUTPUTS / "promotions.csv", index=False, float_format="%.6f",
                      lineterminator="\n")
    (OUTPUTS / "summary.json").write_text(json.dumps(summary, indent=1) + "\n",
                                          encoding="utf-8", newline="\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "cities"}, indent=1))
    for name, c in cities.items():
        p, s, a = c["published"], c["premium"], c["loop_vs_frozen"]["all_hours"]
        b, fa = c["baseline_fixed"], c["false_alarms"]
        print(f"{name:13s} published {p['point']:+6.1f} [{p['lo']:+6.1f},{p['hi']:+6.1f}] served "
              f"{s['point']:+6.1f} [{s['lo']:+6.1f},{s['hi']:+6.1f}] all hours {a['point']:+6.1f} "
              f"[{a['lo']:+6.1f},{a['hi']:+6.1f}] | fixed baseline {b['readings']['point']:+6.1f} "
              f"({c['retrains']}->{b['retrains']} retrains, {b['weeks_changed']} weeks) | false "
              f"alarms {fa['rates']['published']:.2f} rho {fa['lag1']:.2f} n {fa['weeks']} | rmse "
              + " ".join(f"{k} {v:.1f}" for k, v in c["rmse"].items()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
