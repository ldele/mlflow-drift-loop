"""The full-year study's scoring, on worlds whose answer is known. No city data is read."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "scripts")]

import full_year_model as fy  # noqa: E402

from driftloop.config import FEATURES, TARGET  # noqa: E402
from driftloop.data.base import add_cyclical_features  # noqa: E402

START, TEST, WEEKS = pd.Timestamp("2024-02-01"), pd.Timestamp("2025-06-05"), 16


class World:
    """Air driven by weather whose effect turns with the year, and optionally changes for
    good half-way through the training span."""

    forecast_lead_days = 7

    def __init__(self, lasting_change: bool, seed: int = 0) -> None:
        rng = np.random.default_rng(seed)
        stamps = pd.date_range(START, TEST + pd.Timedelta(7 * WEEKS, "D"), freq="h",
                               inclusive="left")
        year = np.cos(2 * np.pi * stamps.dayofyear.to_numpy() / 365.25)
        rows = pd.DataFrame({"timestamp": stamps})
        for name in FEATURES[:-2]:
            rows[name] = rng.normal(size=len(rows))
        rows["temperature"] -= 2 * year
        slope = -4 * year
        if lasting_change:
            slope = slope + 6 * np.clip((stamps - TEST).days.to_numpy() / 56, 0, 1)
        rows[TARGET] = 40 + 15 * year + slope * rows["temperature"] + rng.normal(size=len(rows))
        self.rows = add_cyclical_features(rows)

    def get_data(self, start, end):
        stamps = self.rows["timestamp"]
        return self.rows[(stamps >= start) & (stamps < end)].reset_index(drop=True)


@pytest.fixture(scope="module")
def seasonal():
    return fy.score_city(World(lasting_change=False), START, TEST, WEEKS)


@pytest.fixture(scope="module")
def changed():
    return fy.score_city(World(lasting_change=True), START, TEST, WEEKS)


def test_where_only_the_season_moves_the_frozen_full_year_model_wins(seasonal):
    assert fy.city_reading(seasonal, "frozen", "loop")["point"] > 5
    assert abs(fy.city_reading(seasonal, "expanding", "frozen")["point"]) < 5


def test_where_the_world_changes_for_good_refitting_wins(changed):
    """The study could come out either way, or it would be no test."""
    assert fy.city_reading(changed, "expanding", "frozen")["point"] > 5


def test_every_arm_is_scored_on_the_same_weeks(seasonal):
    assert len(seasonal) == WEEKS
    assert seasonal["week_start"].iloc[0] == TEST
    assert not seasonal[list(fy.ARMS)].isna().any().any()


def test_no_arm_reads_past_the_day_its_forecast_was_issued(monkeypatch):
    """Spies on what is fitted: every fit must end a forecast lead before its week."""
    world, asked = World(lasting_change=False), []
    original = world.get_data
    monkeypatch.setattr(world, "get_data", lambda s, e: asked.append((s, e)) or original(s, e))
    monkeypatch.setattr(fy.served, "replay", lambda source, cfg, plan: fy.served.Replay(
        runs=[fy.served.Run(TEST + pd.Timedelta(7, "D"), served=1)],
        models={1: fy.fit_for(original(START, TEST - pd.Timedelta(7, "D")), cfg)}))
    fy.score_city(world, START, TEST, 1)
    week = (TEST, TEST + pd.Timedelta(7, "D"))
    assert asked.count(week) == 1
    assert all(end <= TEST - pd.Timedelta(7, "D") for s, end in asked if (s, end) != week)


def test_the_interval_across_cities_reads_what_it_is_given():
    rng = np.random.default_rng(0)
    gain = fy.across(np.log(0.9) + rng.normal(0, 0.05, 14))
    assert gain["reading"] == "better" and gain["lo"] < 10 < gain["hi"]
    assert fy.across(np.log(1.1) + rng.normal(0, 0.05, 14))["reading"] == "worse"
    even = fy.across(np.tile([-0.03, 0.03], 7))
    assert even["reading"] == "not shown" and even["about_equal"]


def test_too_few_cities_voids_every_prediction(seasonal):
    result = fy.score({f"city {i}": seasonal.assign(loop=seasonal["loop"] * (1 + i / 50))
                       for i in range(fy.MIN_CITIES - 1)})
    assert set(result["predictions"].values()) == {"void"}


def test_the_test_weeks_start_after_everything_already_read():
    assert fy.TEST_START > pd.Timestamp("2026-07-15")
    assert fy.TEST_END < fy.SCORE_FROM
    names = [name for name, _ in fy.places()]
    assert len(names) == len(set(names)) == 14 and "Kraków" not in names


def test_nothing_is_fetched_before_the_registration_is_committed(tmp_path, monkeypatch, capsys):
    def git(*args):
        subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *args],
                       cwd=tmp_path, check=True, capture_output=True)
    git("init")
    page = tmp_path / "plan.md"
    page.write_text("rules", encoding="utf-8")
    git("commit", "--allow-empty", "-m", "start")
    assert not fy.committed("plan.md", tmp_path)
    git("add", "plan.md")
    assert not fy.committed("plan.md", tmp_path)
    git("commit", "-m", "register")
    assert fy.committed("plan.md", tmp_path)
    page.write_text("other rules", encoding="utf-8")
    assert not fy.committed("plan.md", tmp_path)

    monkeypatch.setattr(fy, "committed", lambda: False)
    monkeypatch.setattr(fy, "gate", lambda: pytest.fail("fetched before registration"))
    monkeypatch.setattr(sys, "argv", ["full_year_model.py", "--gate"])
    assert fy.main() == 1
    assert "nothing is fetched" in capsys.readouterr().out


def test_the_test_weeks_cannot_be_read_early(monkeypatch, capsys):
    monkeypatch.setattr(fy, "committed", lambda: True)
    monkeypatch.setattr(fy, "SCORE_FROM", pd.Timestamp.now() + pd.Timedelta(1, "D"))
    monkeypatch.setattr(fy, "span", lambda *a: pytest.fail("fetched before the test is over"))
    monkeypatch.setattr(sys, "argv", ["full_year_model.py", "--score"])
    assert fy.main() == 1
    assert "scored once" in capsys.readouterr().out
