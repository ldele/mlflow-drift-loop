"""The committed simulated-city results still describe the loop and the alarms as they are."""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

import sweep_knobs as sweep  # noqa: E402

from driftloop.config import SHIPPED, LoopConfig  # noqa: E402


def _line(dial: str, level: float) -> dict[str, str]:
    with (REPO / "outputs" / "sweep.csv").open(encoding="utf-8", newline="") as handle:
        return next(r for r in csv.DictReader(handle) if r["sweep"] == dial and float(r["level"]) == level)


@pytest.mark.parametrize("dial", sweep.DIALS)
def test_a_year_measured_now_is_inside_the_committed_range(dial):
    """Fails when the model, an alarm or the simulated city changes and the file does not."""
    setting = {name: 2.0 if name == dial else 0.0 for name in sweep.DIALS}
    now, line = sweep.measure(**setting, cfg=LoopConfig(**SHIPPED)), _line(dial, 2.0)
    for name in ("max_psi", "perf_drift_ratio", "skill"):
        assert float(line[f"{name}_lo"]) - 1e-3 <= now[name] <= float(line[f"{name}_hi"]) + 1e-3, name


def test_a_summary_line_holds_the_median_the_range_and_the_share_that_fired():
    rows = [{"sweep": "feature_shift", "level": 0.0, "max_psi": v, "perf_drift_ratio": 1.0, "skill": 0.0,
             "psi_rel": 1.0, "perf_rel": 1.0, "psi_fires": v > 1, "ratio_fires": False,
             "skill_fires": False} for v in (0.5, 2.0, 4.0, 3.0)]
    line = sweep.summarise(rows).iloc[0]
    assert (line["max_psi"], line["max_psi_lo"], line["max_psi_hi"]) == (2.5, 0.5, 4.0)
    assert (line["psi_fires"], line["ratio_fires"], line["years"]) == (0.75, 0.0, 4)
