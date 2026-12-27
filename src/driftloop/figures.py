"""Every published figure, from the outputs that produced it, and a check that prose agrees.

The same numbers are restated across the README, evaluation, decisions and
methodology pages, and those pages are rewritten in place. A figure that moves
under a re-run has to be found and edited in every one of them by hand, and
missing one leaves a page asserting something the outputs no longer say.

So a figure in prose carries its key, in a comment that does not render::

    Delhi runs **+49.4% [+34, +62]**<!--fig:delhi.acted--> better week by week.

``check_text`` reads the number and interval written before each marker and
checks them against ``outputs/figures.json`` at the precision the prose chose:
``+49.4`` has to be the canonical value rounded to one decimal, ``+34`` to none.
The prose keeps its own rounding, and cannot keep a stale value.

An interval no output file holds is declared rather than keyed, with the reason
where the next reader will see it::

    +21.9% [−6.9, +32.3]<!--nofig: recorded in sweep_promotion_confidence.py's docstring-->

``figures.json`` is written by ``scripts/figures.py`` from the local outputs, and
is committed because most of those outputs are not: CI checks the prose against
the committed file, and only a machine holding the outputs can check the file.
Out of scope: formatting a figure for a page (the site reads ``data.json``), and
any figure the outputs do not hold.
"""

from __future__ import annotations

import csv
import json
import re
import subprocess
import unicodedata
from dataclasses import dataclass
from pathlib import Path

from driftloop import stats

FIGURES_FILE = "figures.json"

CITY_SLUGS = {
    "Delhi": "delhi",
    "Santiago": "santiago",
    "Kraków": "krakow",
    "Johannesburg": "joburg",
    "Melbourne": "melbourne",
    "Los Angeles": "la",
}

# --------------------------------------------------------------------------- #
# Collecting: outputs/ -> {key: value}                                          #
# --------------------------------------------------------------------------- #


def _put(figures: dict[str, float], key: str, point: float, lo: float | None = None,
         hi: float | None = None) -> None:
    figures[key] = point
    if lo is not None and hi is not None:
        figures[f"{key}.lo"] = lo
        figures[f"{key}.hi"] = hi


def _interval(figures: dict[str, float], key: str, block: dict) -> None:
    _put(figures, key, block["point"], block["lo"], block["hi"])


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


# The outputs of the loop as it first shipped live in their own folder, and their
# figures are keyed under ``first.`` so a page can quote an old figure beside the
# new one and have both checked. The intervals and the model ablation there are
# committed; the sweeps are re-made with each script's ``--loop first``.
FIRST_DIR = "first_shipped"
FIRST = "first."


def _uncertainty(data: dict, figures: dict[str, float], prefix: str = "") -> None:
    for city in data["cities"]:
        slug = prefix + CITY_SLUGS[city["label"]]
        figures[f"{slug}.weeks"] = city["weeks"]
        figures[f"{slug}.retrains"] = city["retrains"]
        figures[f"{slug}.promotions"] = city["promotions"]
        _interval(figures, f"{slug}.replay", city["interval"]["across_replay"])
        acted = city["interval"]["when_it_acted"]
        _interval(figures, f"{slug}.acted", acted)
        figures[f"{slug}.acted.n"] = acted["n"]
        figures[f"{slug}.acted.n_eff"] = acted["n_effective"]
        # The headline since 2026-12-27, at 99%. The first loop's file predates it.
        if "when_it_served" in city["interval"]:
            served = city["interval"]["when_it_served"]
            _interval(figures, f"{slug}.served", served)
            figures[f"{slug}.served.n"] = served["n"]
            figures[f"{slug}.served.n_eff"] = served["n_effective"]
        # Win rates carry Wilson's interval, not the bootstrap's: see
        # stats.wilson_interval for why the bootstrap fails at 100%.
        won = city["point"]["win_rate"]
        lo, hi = stats.wilson_interval(round(won * acted["n"] / 100), acted["n"])
        _put(figures, f"{slug}.won", won, lo, hi)
        # The bootstrap's own win-rate interval, kept only because the page quotes
        # it failing: [100, 100] wherever a city won every window it acted on.
        _interval(figures, f"{slug}.won.bootstrap", city["interval"]["win_rate"])

    gate = data["gate"]
    for length in ("short", "long"):
        summary = gate["summary"][length]
        figures[f"{prefix}gate.{length}.n"] = summary["n"]
        figures[f"{prefix}gate.{length}.harmful"] = summary["harmful"]
        # The share that came out harmful, with Wilson's interval as the win rates
        # carry it: the one claim a group of three can support.
        lo, hi = stats.wilson_interval(summary["harmful"], summary["n"])
        _put(figures, f"{prefix}gate.{length}.harmful_rate", 100 * summary["harmful"] / summary["n"], lo, hi)
        for part in ("exam", "delivered", "delivered_served"):
            if part not in gate["interval"][length]:
                continue
            block = gate["interval"][length][part]
            # An interval over three promotions is infinite, and not a figure.
            bounded = abs(block["lo"]) != float("inf")
            _put(figures, f"{prefix}gate.{length}.{part}", block["point"],
                 block["lo"] if bounded else None, block["hi"] if bounded else None)


def _premium(figures: dict[str, float], key: str, row: dict[str, str]) -> None:
    """A premium and its interval. None where nothing was promoted; no interval where
    one window cannot bound it."""
    if not row["premium"]:
        return
    lo, hi = float(row["premium_lo"]), float(row["premium_hi"])
    bounded = abs(lo) != float("inf")
    _put(figures, key, float(row["premium"]), lo if bounded else None, hi if bounded else None)


def _ablation(rows: list[dict[str, str]], figures: dict[str, float]) -> None:
    arms: dict[str, dict[str, float]] = {}
    for row in rows:
        slug = CITY_SLUGS[row["city"]]
        _premium(figures, f"ablation.{slug}.{row['kind']}", row)
        figures[f"ablation.{slug}.{row['kind']}.rmse"] = float(row["median_rmse"])
        arms.setdefault(slug, {})[row["kind"]] = float(row["premium"])
    # The decomposition the README quotes: what the shipped alpha costs, then
    # what linearity costs, each in points of premium.
    for slug, premium in arms.items():
        figures[f"ablation.{slug}.alpha_points"] = premium["ridge"] - premium["ridge_tuned"]
        figures[f"ablation.{slug}.linearity_points"] = premium["ridge_tuned"] - premium["gbm_tuned"]


def _ablation_paired(data: dict, figures: dict[str, float]) -> None:
    """Tuned Ridge's premium minus the tuned tree's, in points, over the weeks both
    retrained. No interval where too few weeks are shared to resample."""
    for comparison in data["comparisons"]:
        slug = CITY_SLUGS[comparison["city"]]
        figures[f"ablation.{slug}.shared_weeks"] = comparison["shared_weeks"]
        if "ridge_minus_gbm" in comparison:
            _put(figures, f"ablation.{slug}.ridge_minus_gbm", comparison["ridge_minus_gbm"],
                 comparison["ridge_minus_gbm_lo"], comparison["ridge_minus_gbm_hi"])


def _holdout(rows: list[dict[str, str]], figures: dict[str, float]) -> None:
    """Every exam length against the shipped seven days, over the runs every arm shares."""
    for row in rows:
        days = int(row["holdout"])
        key = f"holdout.{CITY_SLUGS[row['city']]}.{days}d"
        figures[f"{key}.retrains"] = int(row["retrains"])
        figures[f"{key}.promotions"] = int(row["promotions"])
        # Over the shared runs, not the arm's own span: the median the page compares.
        figures[f"{key}.rmse"] = float(row["median_rmse_common"])
        if days != 7:  # the seven-day row is the reference, compared with itself
            _put(figures, f"{key}.all", float(row["vs_7d"]),
                 float(row["vs_7d_lo"]), float(row["vs_7d_hi"]))


# Each mechanism sweep: its output file, the key prefix, and the column naming the arm.
SWEEPS = (
    ("skill_floor_sweep.csv", "floor", "floor"),
    ("recertify_sweep.csv", "recertify", "cadence"),
    ("promotion_confidence_sweep.csv", "confidence", "confidence"),
    ("probation_sweep.csv", "probation", "probation"),
)


def _sweep(rows: list[dict[str, str]], prefix: str, arm: str, figures: dict[str, float]) -> None:
    """Every arm against the ``off`` arm, over every week and over the weeks it acted."""
    for row in rows:
        key = f"{prefix}.{CITY_SLUGS[row['city']]}.{row[arm]}"
        figures[f"{key}.retrains"] = int(row["retrains"])
        figures[f"{key}.promotions"] = int(row["promotions"])
        figures[f"{key}.differing"] = int(row["differing_weeks"])
        if "longest_silence" in row:
            figures[f"{key}.silence"] = int(row["longest_silence"])
        if row["vs_off_acted"]:
            _put(figures, f"{key}.acted", float(row["vs_off_acted"]),
                 float(row["vs_off_acted_lo"]), float(row["vs_off_acted_hi"]))
            _put(figures, f"{key}.all", float(row["vs_off"]),
                 float(row["vs_off_lo"]), float(row["vs_off_hi"]))


def _rebaseline(rows: list[dict[str, str]], figures: dict[str, float]) -> None:
    for row in rows:
        key = f"rebaseline.{CITY_SLUGS[row['city']]}.{row['arm']}"
        _premium(figures, key, row)
        figures[f"{key}.rmse"] = float(row["median_rmse"])
        figures[f"{key}.retrains"] = int(row["retrains"])
        figures[f"{key}.promotions"] = int(row["promotions"])
        figures[f"{key}.fires"] = int(row["fires"])
        figures[f"{key}.silence"] = int(row["longest_silence"])


# The second alarm on cities outside the six (scripts/held_out_cities.py).
HELD_OUT_DIR = "held_out"


def _city_slug(name: str) -> str:
    """ "São Paulo" -> "sao_paulo": a key a comment in any page can carry."""
    plain = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    return plain.lower().replace(" ", "_")


def _held_out(rows: list[dict[str, str]], figures: dict[str, float]) -> None:
    """Each arm's longest silence and error, and the alarm-on arm against the off."""
    for row in rows:
        city = f"heldout.{_city_slug(row['city'])}"
        arm = "off" if row["floor"] == "off" else "on"
        figures[f"{city}.runs"] = int(row["runs"])
        figures[f"{city}.{arm}.silence"] = int(row["longest_silence"])
        figures[f"{city}.{arm}.retrains"] = int(row["retrains"])
        figures[f"{city}.{arm}.rmse"] = float(row["median_rmse"])
        if arm == "off":
            continue
        figures[f"{city}.changed"] = int(row["differing_weeks"])
        if row["vs_off_acted"]:
            lo, hi = float(row["vs_off_acted_lo"]), float(row["vs_off_acted_hi"])
            # One changed week cannot bound anything, and is not given an interval.
            bounded = abs(lo) != float("inf")
            _put(figures, f"{city}.acted", float(row["vs_off_acted"]),
                 lo if bounded else None, hi if bounded else None)


def _held_out_premium(rows: list[dict[str, str]], summary: dict, figures: dict[str, float]) -> None:
    """What retraining is worth on the nine, each city's swing, and the registered score
    (scripts/held_out_premium.py). The six cities' swings are keyed under ``swing.``."""
    for row in rows:
        if row["group"] == "six":
            figures[f"swing.{CITY_SLUGS[row['city']]}"] = float(row["swing"])
            continue
        city = f"heldout.{_city_slug(row['city'])}"
        figures[f"{city}.swing"] = float(row["swing"])
        figures[f"{city}.premium.n"] = int(row["acted"])
        if row["premium"]:
            lo, hi = float(row["premium_lo"]), float(row["premium_hi"])
            bounded = abs(lo) != float("inf")
            _put(figures, f"{city}.premium", float(row["premium"]),
                 lo if bounded else None, hi if bounded else None)
            figures[f"{city}.premium.n_eff"] = float(row["n_eff"])
    figures["heldout.threshold"] = summary["threshold"]
    figures["heldout.p1.correct"] = summary["p1"]["correct"]
    figures["heldout.p1.pays"] = summary["p1"]["observed_pays"]
    figures["heldout.p1.predicted"] = summary["p1"]["predicted_pays"]
    figures["heldout.p1.chance"] = summary["p1"]["chance"]
    figures["heldout.spearman"] = summary["spearman"]


# The loop against retraining on a calendar (scripts/calendar_baseline.py), keyed
# under ``calendar.``. The six use their usual slugs and the nine their plain ones.
CALENDAR_DIR = "calendar"
_CALENDAR_ARMS = {"shipped": "shipped", "weekly_exam": "exam", "weekly_refit": "refit"}


def _calendar_slug(name: str) -> str:
    return CITY_SLUGS.get(name) or _city_slug(name)


def _calendar(arms: list[dict[str, str]], comparisons: list[dict[str, str]], scores: dict,
              figures: dict[str, float]) -> None:
    """Each arm's cost, each comparison with its interval, and the registered verdicts."""
    for row in arms:
        key = f"calendar.{_calendar_slug(row['city'])}.{_CALENDAR_ARMS[row['arm']]}"
        figures[f"{key}.runs"] = int(row["runs"])
        figures[f"{key}.retrains"] = int(row["retrains"])
        figures[f"{key}.promotions"] = int(row["promotions"])
    for row in comparisons:
        pair = f"{_CALENDAR_ARMS[row['x']]}_vs_{_CALENDAR_ARMS[row['y']]}"
        key = f"calendar.{_calendar_slug(row['city'])}.{pair}"
        figures[f"{key}.differing"] = int(row["differing"])
        # Fewer differing weeks than the registered minimum carries no interval.
        if row["acted"]:
            _put(figures, key, float(row["acted"]), float(row["acted_lo"]), float(row["acted_hi"]))
        # The same comparison over every week, ties included: reported, not scored.
        if row["all_weeks"]:
            _put(figures, f"{key}.all_weeks", float(row["all_weeks"]),
                 float(row["all_weeks_lo"]), float(row["all_weeks_hi"]))
    for name, verdict in scores["verdicts"].items():
        x, y = name.split("_vs_")
        pair = f"calendar.{_CALENDAR_ARMS[x]}_vs_{_CALENDAR_ARMS[y]}"
        figures[f"{pair}.better"] = verdict["better"]
        figures[f"{pair}.worse"] = verdict["worse"]
    figures["calendar.p4.half_or_more"] = scores["p4_cities_half_or_more"]


# Why a forecast was wrong (scripts/split_error.py), keyed under ``split.`` with the
# calendar test's slugs. Shares are written as percentages of the served error.
SPLIT_DIR = "split"
_SPLIT_PARTS = ("weather", "relation", "unexplained")


def _split(cities: list[dict[str, str]], scores: dict, described: dict,
           figures: dict[str, float]) -> None:
    """Each city's three parts, the registered score, and what is reported beside it."""
    for row in cities:
        key = f"split.{_calendar_slug(row['city'])}"
        figures[f"{key}.weeks"] = int(row["weeks"])
        for part in _SPLIT_PARTS:
            _put(figures, f"{key}.{part}", 100 * float(row[part]),
                 100 * float(row[f"{part}_lo"]), 100 * float(row[f"{part}_hi"]))
            for days in (14, 56):
                figures[f"{key}.{part}_{days}"] = 100 * float(row[f"{part}_{days}"])
        figures[f"{key}.interaction"] = 100 * float(row["interaction"])
        figures[f"{key}.reach"] = 100 * float(row["reach"])
        figures[f"{key}.retrain_weeks"] = int(row["retrain_weeks"])
        figures[f"{key}.retrain_weeks_relation"] = int(row["retrain_weeks_relation"])

    figures["split.entering"] = scores["entering"]
    figures["split.two_thirds"] = scores["two_thirds"]
    for name, count in (("p1", "unexplained_largest"), ("p2", "relation_smallest")):
        block = scores[name.upper()]
        figures[f"split.{name}.count"] = block[count]
        _put(figures, f"split.{name}.share", 100 * block[count] / block["of"], *block["wilson"])
    figures["split.p3.rho"] = scores["P3"]["rho"]
    figures["split.p3.p"] = scores["P3"]["p"]
    p4 = scores["P4"]
    figures["split.p4.weeks"] = p4["retrain_weeks"]
    figures["split.p4.relation"] = p4["relation_largest"]
    _put(figures, "split.p4.share", 100 * p4["share"], *p4["wilson"])
    # The same share with cities resampled, since a city's weeks are not independent.
    _put(figures, "split.p4.by_city", 100 * p4["share"],
         100 * p4["city_bootstrap"][0], 100 * p4["city_bootstrap"][1])

    positive = scores["positive_control"]
    figures["split.positive.low"] = 100 * positive["relation_low"]
    figures["split.positive.high"] = 100 * positive["relation_high"]
    _put(figures, "split.positive.difference", 100 * positive["difference"],
         100 * positive["lo"], 100 * positive["hi"])
    for control in ("reproduction", "inert"):
        figures[f"split.{control}.min"] = described[f"{control}_error"]["min"]
        figures[f"split.{control}.max"] = described[f"{control}_error"]["max"]

    # Reported, not scored.
    for part, block in described["means"].items():
        _put(figures, f"split.mean.{part}", 100 * block["point"], 100 * block["lo"], 100 * block["hi"])
        figures[f"split.median.{part}"] = 100 * block["median"]
    for days, window in described["windows"].items():
        for which in ("largest", "smallest"):
            for part, count in window[which].items():
                figures[f"split.window_{days}.{which}.{part}"] = count
        for part, share in window["means"].items():
            figures[f"split.window_{days}.mean.{part}"] = 100 * share
    for name in ("mean", "median", "min", "max"):
        figures[f"split.reach.{name}"] = 100 * described["reach"][name]
    other = described["other_weeks"]
    figures["split.other_weeks"] = other["weeks"]
    figures["split.other_weeks.relation"] = other["relation_largest"]
    figures["split.other_weeks.share"] = 100 * other["share"]
    for group, block in described["groups"].items():
        figures[f"split.p3.{group}.rho"] = block["rho"]


# What the corrections of 2026-12-27 change (scripts/correction.py), and the season check
# (scripts/season_check.py), keyed under ``correction.`` with the same slugs.
CORRECTION_DIR = "correction"


def _bounded(figures: dict[str, float], key: str, block: dict) -> None:
    """A figure with its interval, or alone when too few observations gave it none."""
    _put(figures, key, block["point"], block["lo"], block["hi"])


def _correction(summary: dict, season: dict, figures: dict[str, float]) -> None:
    for name, city in summary["cities"].items():
        key = f"correction.{_calendar_slug(name)}"
        _bounded(figures, f"{key}.premium", city["premium"])
        _bounded(figures, f"{key}.premium_99", city["intervals"]["level_99"])
        for pair in ("loop_vs_frozen", "refit_vs_loop", "loop_vs_profile"):
            _bounded(figures, f"{key}.{pair}", city[pair]["all_hours"])
        for arm, value in city["rmse"].items():
            figures[f"{key}.rmse.{arm}"] = value
        figures[f"{key}.false_alarms"] = 100 * city["false_alarms"]["rates"]["published"]
        figures[f"{key}.weeks_changed"] = city["baseline_fixed"]["weeks_changed"]
    for name, block in summary["counts"].items():
        for part, value in (block.items() if isinstance(block, dict) else [(None, block)]):
            figures[f"correction.count.{name}" + (f".{part}" if part else "")] = value
    for name, value in summary["lower_rmse_than_loop"].items():
        figures[f"correction.count.lower_rmse.{name}"] = value
    for name, block in summary["false_alarms"].items():
        for part, value in block.items():
            figures[f"correction.interval.{name}.{part}"] = value
    for group, spans in summary["exam"].items():
        for span, block in spans.items():
            key = f"correction.exam.{group}.{span}"
            figures[f"{key}.n"], figures[f"{key}.harmful"] = block["n"], block["harmful"]
            _bounded(figures, f"{key}.exam", block["exam_margin"])
            _bounded(figures, f"{key}.delivered", block["delivered_margin"])
    for arm in ("loop", "calendar"):
        figures[f"correction.seconds.{arm}"] = summary["seconds"][arm]
        figures[f"correction.fits.{arm}"] = summary["fits"][arm]
    figures["correction.seconds.saved"] = summary["seconds"]["calendar"] - summary["seconds"]["loop"]
    figures["correction.seconds.per_fit"] = summary["seconds_per_fit"]

    for name, value in season["reading"].items():
        if name != "call":
            figures[f"season.{name}"] = value
    for name, city in season["cities"].items():
        for part in ("away", "returned"):
            figures[f"season.{_calendar_slug(name)}.{part}"] = city[part]["refit_lower_pct"]


def _control(rows: list[dict[str, str]], figures: dict[str, float]) -> None:
    """The two alarms on the simulated city (scripts/sweep_knobs.py): each reading with its
    dial at the top, against the dial at zero, with the lowest and highest simulated year in
    place of an interval; and the years in which each alarm fires."""
    for dial, key in (("feature_shift", "weather"), ("drift_strength", "relation")):
        steps = [row for row in rows if row["sweep"] == dial]
        zero, top = steps[0], steps[-1]
        years = int(zero["years"])
        for name in ("psi", "perf"):
            _put(figures, f"control.{key}.{name}", *(float(top[f"{name}_rel{end}"]) for end in ("", "_lo", "_hi")))
        for alarm in ("psi", "ratio", "skill"):
            figures[f"control.{key}.{alarm}_years"] = round(years * float(top[f"{alarm}_fires"]))
        figures[f"control.{key}.half.ratio_years"] = round(years * float(next(
            row for row in steps if float(row["level"]) == 0.5)["ratio_fires"]))
    figures["control.years"] = years
    figures["control.zero.psi"] = float(zero["max_psi"])
    figures["control.zero.psi_years"] = round(years * float(zero["psi_fires"]))
    figures["control.zero.ratio_years"] = round(years * float(zero["ratio_fires"]))


def _loop(outputs: Path) -> dict[str, float]:
    """Every figure one loop's outputs hold, under its bare key."""
    figures: dict[str, float] = {}
    _uncertainty(json.loads((outputs / "uncertainty.json").read_text(encoding="utf-8")), figures)
    _ablation(_rows(outputs / "model_ablation.csv"), figures)
    _ablation_paired(
        json.loads((outputs / "model_ablation_series.json").read_text(encoding="utf-8")), figures
    )
    _holdout(_rows(outputs / "holdout_sweep.csv"), figures)
    for name, prefix, arm in SWEEPS:
        _sweep(_rows(outputs / name), prefix, arm, figures)
    return figures


def collect(outputs: Path) -> dict[str, float]:
    """Every keyed figure, read from the output files that hold it.

    The loop as it ships under bare keys, the loop as first shipped under
    ``first.``, and the re-baseline, which holds both, under its own.

    Raises FileNotFoundError when an output is missing: a partial set would
    write a figures file that silently drops the keys prose still cites.
    """
    figures = _loop(outputs)
    figures.update({FIRST + key: value for key, value in _loop(outputs / FIRST_DIR).items()})
    _rebaseline(_rows(outputs / "rebaseline.csv"), figures)
    _held_out(_rows(outputs / HELD_OUT_DIR / "alarm.csv"), figures)
    _held_out_premium(
        _rows(outputs / HELD_OUT_DIR / "premium.csv"),
        json.loads((outputs / HELD_OUT_DIR / "premium.json").read_text(encoding="utf-8")),
        figures,
    )
    _calendar(
        _rows(outputs / CALENDAR_DIR / "arms.csv"),
        _rows(outputs / CALENDAR_DIR / "comparisons.csv"),
        json.loads((outputs / CALENDAR_DIR / "scores.json").read_text(encoding="utf-8")),
        figures,
    )
    _split(
        _rows(outputs / SPLIT_DIR / "cities.csv"),
        json.loads((outputs / SPLIT_DIR / "scores.json").read_text(encoding="utf-8")),
        json.loads((outputs / SPLIT_DIR / "described.json").read_text(encoding="utf-8")),
        figures,
    )
    _correction(
        json.loads((outputs / CORRECTION_DIR / "summary.json").read_text(encoding="utf-8")),
        json.loads((outputs / CORRECTION_DIR / "season.json").read_text(encoding="utf-8")),
        figures,
    )
    _control(_rows(outputs / "sweep.csv"), figures)
    return {
        key: value if isinstance(value, int) else round(float(value), 4)
        for key, value in sorted(figures.items())
    }


def documents(root: Path) -> list[Path]:
    """Every tracked page whose figures are checked. HISTORY.md is left out because it
    quotes superseded figures on purpose: they are the record, not a claim."""
    listed = subprocess.run(
        ["git", "ls-files", "*.md"], cwd=root, capture_output=True, text=True, check=True
    ).stdout.split()
    return [root / name for name in listed if name != "docs/HISTORY.md"]


def load(outputs: Path) -> dict[str, float]:
    """The committed figures, as ``scripts/figures.py`` last wrote them."""
    return json.loads((outputs / FIGURES_FILE).read_text(encoding="utf-8"))


# --------------------------------------------------------------------------- #
# Checking: prose -> the figures it cites                                       #
# --------------------------------------------------------------------------- #

_NUM = r"[−+-]?\d+(?:\.\d+)?"
_UNIT = r"(?:\s*(?:µg/m³|points?|weeks?|w))?"
MARKER = re.compile(r"<!--\s*(?:fig:(?P<key>[\w.+\-]+)|nofig:[^>]*?)\s*-->")
# The figure written immediately before a marker: a point, an interval, or both,
# optionally bold. Anchored at the end so it reads the last figure, not the first.
_BEFORE = re.compile(
    rf"(?:(?P<point>{_NUM})%?{_UNIT}\s*)?"
    rf"(?:\[(?P<lo>{_NUM})%?,\s*(?P<hi>{_NUM})%?\])?[*_]*\s*\Z"
)
_INTERVAL = re.compile(rf"(?:{_NUM}%?\s*)?\[{_NUM}%?,\s*{_NUM}%?\][*_]*")


@dataclass(frozen=True)
class Problem:
    line: int
    key: str
    message: str

    def __str__(self) -> str:
        return f"line {self.line}: {self.key}: {self.message}"


def _number(text: str) -> tuple[float, int]:
    """The value written, and how many decimals it was written to."""
    text = text.replace("−", "-")
    decimals = len(text.split(".")[1]) if "." in text else 0
    return float(text), decimals


def _agrees(written: str, canonical: float) -> bool:
    value, decimals = _number(written)
    return abs(value - canonical) <= 0.5 * 10**-decimals + 1e-9


def check_text(text: str, figures: dict[str, float]) -> list[Problem]:
    """Every keyed figure in ``text`` that disagrees with ``figures``, or cannot be read."""
    problems = []
    for match in MARKER.finditer(text):
        key = match.group("key")
        if key is None:
            continue
        line = text.count("\n", 0, match.start()) + 1
        before = text[text.rfind("\n", 0, match.start()) + 1 : match.start()]
        # Stop at the previous marker, so two figures on one line stay apart.
        previous = list(MARKER.finditer(before))
        if previous:
            before = before[previous[-1].end() :]
        written = _BEFORE.search(before)
        if written is None or (written.group("point") is None and written.group("lo") is None):
            problems.append(Problem(line, key, "no figure written before the marker"))
            continue
        for part, suffix in (("point", ""), ("lo", ".lo"), ("hi", ".hi")):
            value = written.group(part)
            if value is None:
                continue
            if key + suffix not in figures:
                problems.append(Problem(line, key + suffix, "no such figure"))
            elif not _agrees(value, figures[key + suffix]):
                problems.append(Problem(
                    line, key + suffix,
                    f"prose says {value}, outputs say {figures[key + suffix]:g}",
                ))
    return problems


def unbound(text: str) -> list[tuple[int, str]]:
    """Every interval in ``text`` that carries neither a key nor a declared reason."""
    found = []
    for match in _INTERVAL.finditer(text):
        if not MARKER.match(text, match.end()):
            found.append((text.count("\n", 0, match.start()) + 1, match.group()))
    return found
