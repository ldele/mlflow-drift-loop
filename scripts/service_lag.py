"""What if a promoted model could only answer for forecasts issued after its promotion?

    python scripts/service_lag.py          # about 20 seconds, from the committed data

Every score here counts a model as serving from the day it wins its exam. A forecast made
seven days ahead for that first week was due before the exam was over, so an operator would
have sent the old model's. This scores the six cities both ways: as published, and with each
new model taking over one week later.

Written after the published results were known. It describes; it does not test.
Writes outputs/correction/service_lag.json.
"""

from __future__ import annotations

import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"

import numpy as np  # noqa: E402

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

sys.path[:0] = [str(Path(__file__).resolve().parent)]

import held_out_premium as prem  # noqa: E402

from driftloop import served, stats  # noqa: E402
from driftloop.config import FEATURES, PROFILES, SHIPPED, TARGET, LoopConfig  # noqa: E402
from driftloop.data import OpenMeteoSource  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "outputs" / "correction" / "service_lag.json"


def answering(versions: list[int]) -> list[int]:
    """The version whose forecasts were already out each week: last week's."""
    return versions[:1] + versions[:-1]


def premium(model: np.ndarray, first: np.ndarray, versions: list[int]) -> dict:
    """Percent less RMSE than the first model in the median week a later one answered for."""
    acted = np.asarray(versions) != 1
    found = stats.block_bootstrap(
        (model[acted], first[acted]), stats.pct_improvement_paired, alpha=stats.HEADLINE_ALPHA)
    return {"point": found.point, "lo": found.lo, "hi": found.hi, "n": found.n}


def score(key: str) -> tuple[str, dict]:
    profile = PROFILES[key]
    source = OpenMeteoSource(profile.location)
    found = served.replay(source, LoopConfig(**SHIPPED), profile.replay)
    now = [run.served for run in found.runs]
    later = answering(now)

    def errors(versions: list[int]) -> np.ndarray:
        out = []
        for run, version in zip(found.runs, versions, strict=True):
            hours = source.get_data(run.as_of - 7 * served.DAY, run.as_of)
            miss = hours[TARGET].to_numpy(float) - found.models[version].pipeline.predict(hours[FEATURES])
            out.append(float(np.sqrt(np.mean(miss ** 2))))
        return np.array(out)

    first = errors([1] * len(now))
    return profile.label, {"published": premium(errors(now), first, now),
                           "one_week_later": premium(errors(later), first, later)}


def main() -> int:
    with ProcessPoolExecutor(max_workers=6) as pool:
        found = dict(pool.map(score, prem.SIX))
    OUT.write_text(json.dumps(found, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    for city, row in found.items():
        print(f"{city:13s} " + "  ".join(
            f"{name} {v['point']:+.1f} [{v['lo']:+.1f}, {v['hi']:+.1f}]" for name, v in row.items()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
