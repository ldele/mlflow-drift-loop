"""The published site's local references resolve.

Cheap, and it guards a failure mode with no other alarm on it: the stylesheet
was inline in ``index.html`` until a second page needed it, and a mistyped
``href`` after that split would serve both pages completely unstyled while every
other test still passed. Same for the scripts, and for the cross-links between
the two pages.

Only local paths are checked. The Plotly CDN tag is deliberately skipped: a test
that reaches the network fails on a train.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

SITE = Path(__file__).resolve().parents[1] / "site"
PAGES = ["index.html", "compare.html"]

# src="..." / href="..." that are not absolute URLs, protocol-relative, anchors,
# or mailto: links.
LOCAL_REF = re.compile(r'(?:src|href)="(?!https?:|//|#|mailto:)([^"]+)"')


@pytest.mark.parametrize("page", PAGES)
def test_page_exists(page: str) -> None:
    assert (SITE / page).is_file(), f"{page} is missing from site/"


@pytest.mark.parametrize("page", PAGES)
def test_every_local_reference_resolves(page: str) -> None:
    html = (SITE / page).read_text(encoding="utf-8")
    refs = sorted(set(LOCAL_REF.findall(html)))
    assert refs, f"{page} references nothing local, which means the regex stopped matching"

    # data.json and the per-city CSVs are build outputs rather than committed
    # source, so their absence is a "run build_site.py" state and not a broken
    # link. Everything else has to be on disk.
    generated = {"data.json"}
    missing = [
        ref for ref in refs
        if ref not in generated and not ref.endswith(".csv") and not (SITE / ref.split("#")[0]).is_file()
    ]
    # A link to a section of another page needs that section to be there.
    missing += [
        ref for ref in refs
        if "#" in ref and (SITE / ref.split("#")[0]).is_file()
        and f'id="{ref.split("#")[1]}"' not in (SITE / ref.split("#")[0]).read_text(encoding="utf-8")
    ]
    assert not missing, f"{page} points at files that do not exist: {missing}"


def test_the_two_pages_link_to_each_other() -> None:
    """Either page is a dead end without the other."""
    index = (SITE / "index.html").read_text(encoding="utf-8")
    compare = (SITE / "compare.html").read_text(encoding="utf-8")
    assert 'href="compare.html"' in index, "index.html never offers the all-cities view"
    assert 'href="index.html"' in compare, "compare.html has no way back"


def test_both_pages_share_one_stylesheet() -> None:
    """Two copies of the palette drift apart; the theme variables exist so a
    colour is defined once."""
    for page in PAGES:
        html = (SITE / page).read_text(encoding="utf-8")
        assert 'href="shared.css"' in html, f"{page} does not use the shared stylesheet"
        assert "<style>" not in html, f"{page} has reintroduced inline CSS"

    css = (SITE / "shared.css").read_text(encoding="utf-8")
    # The tokens both pages' JS palettes are written against.
    for token in ("--surface", "--ink", "--muted", "--good", "--warn", "--crit"):
        assert token in css, f"shared.css is missing {token}"


def test_the_published_payload_never_shows_an_estimate_without_its_interval() -> None:
    """A number on the page carries its range, the same rule the docs follow.

    Printing Melbourne's +1.2% in the same green as Delhi's +49.4% claims two
    findings where there is one, which is the error `docs/evaluation.md` is
    written against. This makes it hard to reintroduce on the page while the
    documents say otherwise.

    Skipped when `data.json` has not been built, which is a "run build_site.py"
    state rather than a failure.
    """
    import json

    payload = SITE / "data.json"
    if not payload.is_file():
        pytest.skip("site/data.json not built")

    data = json.loads(payload.read_text(encoding="utf-8"))
    profiles = data["profiles"] if isinstance(data, dict) and "profiles" in data else data
    items = profiles.items() if isinstance(profiles, dict) else [(p["key"], p) for p in profiles]

    bare = []
    for key, profile in items:
        stats = profile.get("stats") or {}
        if stats.get("retrain_acted") is None:
            continue
        for field in ("retrain_acted_lo", "retrain_acted_hi", "retrain_acted_real"):
            if stats.get(field) is None:
                bare.append(f"{key}.{field}")
    assert not bare, f"published estimates with no interval attached: {bare}"


def test_at_least_one_city_is_published_as_not_distinguishable_from_zero() -> None:
    """Kraków and Melbourne do not clear zero, and the page has to say so.

    A guard against the interval fields being present but always true, which
    would pass the test above while telling the reader nothing. If a rerun ever
    makes every city a finding, this fails and the claim gets re-checked by a
    human rather than quietly widened.
    """
    import json

    payload = SITE / "data.json"
    if not payload.is_file():
        pytest.skip("site/data.json not built")

    data = json.loads(payload.read_text(encoding="utf-8"))
    profiles = data["profiles"] if isinstance(data, dict) and "profiles" in data else data
    items = profiles.values() if isinstance(profiles, dict) else profiles
    judged = [p["stats"] for p in items if (p.get("stats") or {}).get("retrain_acted_real") is not None]
    assert judged, "no city carries a verdict at all"
    assert not all(s["retrain_acted_real"] for s in judged), (
        "every city now reads as a finding; re-check before publishing"
    )


def test_the_ablation_publishes_its_validity_check_with_the_margin() -> None:
    """The section that can take the headline away carries its own caveats.

    The ablation compares model *classes* only where the tuned tree is really the
    better model; where it is not, both arms are misspecified and the comparison
    says nothing about linearity. A page that prints the premiums without that
    check invites the reader to conclude something the experiment did not
    establish, which is the exact mistake an earlier version of this analysis
    made.

    The margin, not just the boolean: it is 0.02 µg/m³ in Los Angeles, and a
    check that passes by 0.02 should be visible as one.
    """
    import json

    payload = SITE / "data.json"
    if not payload.is_file():
        pytest.skip("site/data.json not built")

    ablation = json.loads(payload.read_text(encoding="utf-8")).get("ablation")
    if not ablation:
        pytest.skip("outputs/model_ablation.csv not built")

    for city in ablation["cities"]:
        check = city.get("tree_is_better")
        assert check and check.get("margin") is not None, (
            f"{city['city']} publishes premiums with no model-quality check"
        )
        for arm in city["arms"]:
            missing = [f for f in ("lo", "hi", "real") if arm.get(f) is None]
            assert not missing, f"{city['city']}/{arm['kind']} premium is missing {missing}"


def test_the_committed_ablation_still_matches_the_loop_it_describes() -> None:
    """The ablation snapshot has not gone stale against the rest of the page.

    The replay behind this section is expensive and does not change week to week,
    so ``outputs/model_ablation*`` is committed and the weekly rebuild reads it
    rather than re-running it. Change a loop threshold and every other number on
    the page moves while these do not.

    ``build_site`` compares the ablation's untouched Ridge arm, which is the loop
    as it ships, against the premium it measured for the same city on the same
    run; the page refuses to draw the charts where they disagree. This fails the
    build instead, so the disagreement is caught before it is published.
    """
    import json

    payload = SITE / "data.json"
    if not payload.is_file():
        pytest.skip("site/data.json not built")

    ablation = json.loads(payload.read_text(encoding="utf-8")).get("ablation")
    if not ablation:
        pytest.skip("outputs/model_ablation.csv not built")

    stale = [
        f"{c['city']}: ablation says {c['reproduces_published']['arm']:+.1f}%, "
        f"the page says {c['reproduces_published']['published']:+.1f}%"
        for c in ablation["cities"]
        if c.get("reproduces_published") and not c["reproduces_published"]["passed"]
    ]
    assert not stale, "re-run scripts/ablate_model.py -- " + "; ".join(stale)


def _calendar() -> dict:
    import json

    payload = SITE / "data.json"
    if not payload.is_file():
        pytest.skip("site/data.json not built")
    calendar = json.loads(payload.read_text(encoding="utf-8")).get("calendar")
    if not calendar:
        pytest.skip("outputs/calendar/ not built")
    return calendar


def test_the_calendar_test_publishes_each_dot_with_its_interval_and_reading() -> None:
    """Every city on the two calendar charts carries its range and its verdict.

    The colour of a dot is the registered reading, so a comparison published
    without one would be drawn as "covers zero" whatever its interval says.
    """
    calendar = _calendar()
    assert len(calendar["cities"]) == 15
    for city in calendar["cities"]:
        for key in ("refit_vs_shipped", "exam_vs_refit"):
            comparison = city[key]
            missing = [f for f in ("value", "lo", "hi") if comparison.get(f) is None]
            assert not missing, f"{city['city']}/{key} is missing {missing}"
            assert comparison["reading"] in ("better", "worse", "not shown")
            # The note quotes the every-week figure beside the registered one.
            every = comparison.get("all_weeks") or {}
            missing = [f for f in ("value", "lo", "hi") if every.get(f) is None]
            assert not missing, f"{city['city']}/{key} all-weeks is missing {missing}"


def test_the_committed_calendar_test_still_matches_the_loop_it_describes() -> None:
    """The calendar snapshot has not gone stale against the rest of the page.

    Like the ablation, it is committed and read rather than re-run weekly, and
    ``build_site`` checks its shipped arm against the premium this build measured
    for each of the six. The page draws nothing where they disagree; this fails
    the build first.
    """
    stale = [
        f"{s['city']}: calendar says {s['snapshot']:+.1f}%, the page says {s['published']:+.1f}%"
        for s in _calendar()["stale"]
    ]
    assert not stale, "re-run scripts/calendar_baseline.py -- " + "; ".join(stale)


def test_every_chart_carries_a_reading() -> None:
    """No chart ships without a "How to read this" panel behind it.

    The page rebuilds itself weekly and nobody writes a caption for the version
    that comes out, so the reading has to be written once as a rule rather than
    as an observation. That only works if it is attached to every chart; one
    chart without a guide is the one a reader stalls on.

    Checked statically rather than in a browser, because there is no JS test
    runner here. Every ``chartCard`` call must close on an options object naming
    a guide, which is a shape this file can see and a linter cannot.
    """
    # Lookbehind so the declaration of chartCard is not counted as a call of it.
    calls = re.compile(r"(?<!function )chartCard\(\s*jobs,")
    # The options object a chartCard call closes on: `..., { guide: "x" });`.
    # KNOBS entries also carry a `guide:` and are deliberately not matched, since
    # they end in a comma rather than in `);`.
    options = re.compile(r"\{[^{}]*guide:[^{}]*\}\s*\)\s*;")

    for page in ("app.js", "compare.js"):
        src = (SITE / page).read_text(encoding="utf-8")
        n_calls = len(calls.findall(src))
        n_guided = len(options.findall(src))
        assert n_calls, f"{page} has no chartCard calls -- has it been renamed?"
        assert n_calls == n_guided, (
            f"{page}: {n_calls} charts, {n_guided} with a guide. "
            "Every chartCard call needs a `guide:` in its options object."
        )


def test_the_page_still_measures_what_the_committed_rebaseline_says() -> None:
    """The loop the page replays is the one the docs' side-by-side table describes.

    ``outputs/rebaseline.csv`` is committed, and its `fixed` arm is the
    configuration every profile ships. The docs quote it for the old loop against
    the new, so a change to the loop that moves the page's premiums has to move
    that file too. ``build_site`` records both for every city.
    """
    import json

    payload = SITE / "data.json"
    if not payload.is_file():
        pytest.skip("site/data.json not built")

    checks = json.loads(payload.read_text(encoding="utf-8")).get("rebaseline_check")
    if not checks:
        pytest.skip("outputs/rebaseline.csv not built")

    stale = [
        f"{c['city']}: rebaseline says {c['rebaseline']:+.1f}%, the page says {c['page']:+.1f}%"
        for c in checks
        if not c["passed"]
    ]
    assert not stale, "re-run scripts/rebaseline.py -- " + "; ".join(stale)


def test_each_city_story_takes_its_verdict_from_the_interval() -> None:
    """A story says "cut" or "raised" only where the interval clears zero.

    The verdict used to be typed into each story. After the loop was changed two
    of them contradicted the numbers they quoted: one called a gain clear of zero
    "nothing measurable", the other called an interval covering zero "measurably
    harmed".
    """
    import json

    payload = SITE / "data.json"
    if not payload.is_file():
        pytest.skip("site/data.json not built")

    profiles = json.loads(payload.read_text(encoding="utf-8"))["profiles"]
    profiles = list(profiles.values()) if isinstance(profiles, dict) else profiles
    checked = 0
    for profile in profiles:
        stats, story = profile["stats"], profile["story"]
        if stats.get("retrain_acted_real") is None:
            continue
        checked += 1
        if not stats["retrain_acted_real"]:
            assert "includes zero" in story, story
            assert "cut the error" not in story and "raised the error" not in story, story
        elif stats["retrain_acted"] > 0:
            assert "cut the error" in story, story
        else:
            assert "raised the error" in story, story
    assert checked, "no city carries an interval, so nothing was checked"


def test_the_simulated_city_reaches_the_published_page() -> None:
    """Its output was left out of the repository, so the public build dropped the section while
    every local one showed it. Read from the committed file, so a clean checkout fails too."""
    import subprocess

    root = SITE.parent
    tracked = subprocess.run(["git", "ls-files", "outputs/sweep.csv"], cwd=root,
                             capture_output=True, text=True, check=True).stdout
    assert tracked.strip() == "outputs/sweep.csv"


def test_the_page_keeps_the_order_of_a_paper() -> None:
    """Data, methods, results, discussion, conclusion. The page once opened with its findings,
    which asks a reader to accept answers before seeing what they answer."""
    html = (SITE / "index.html").read_text(encoding="utf-8")
    parts = ["data", "methods", "results", "discussion", "conclusion"]
    places = [html.index(f'<section id="{part}" class="part"') for part in parts]
    assert places == sorted(places)
    assert places[-1] < html.index('id="findings-list"') < html.index('<section id="appendix"')
    # Every in-page link, in the page or written by its script, has somewhere to land.
    script = (SITE / "app.js").read_text(encoding="utf-8")
    ids = set(re.findall(r'id="([^"]+)"', html))
    assert set(re.findall(r'href="#([^"]+)"', html + script)) <= ids


def test_each_first_training_period_is_described_as_it_was() -> None:
    """The page said every first model learned from a cleaner season. Los Angeles did not."""
    data = {d["city"]: d for d in _analysis()["data"]}
    cleaner = {city for city, d in data.items() if d["after_mean"] >= 1.2 * d["train_mean"]}
    assert set(data) - cleaner == {"Los Angeles"}
    assert all(d["missing"] == d["repeated"] == 0 for d in data.values())


def _analysis() -> dict:
    import json

    payload = SITE / "data.json"
    if not payload.is_file():
        pytest.skip("site/data.json not built")
    analysis = json.loads(payload.read_text(encoding="utf-8")).get("analysis")
    if not analysis:
        pytest.skip("outputs/correction/ not built")
    return analysis


def test_the_page_lists_every_registered_test() -> None:
    """A registration left off the page would hide a prediction, most likely a failed one."""
    listed = {t["file"] for t in _analysis()["registered"]}
    held = {f"docs/registrations/{p.name}" for p in (SITE.parent / "docs" / "registrations").glob("*.md")}
    assert listed == held


def test_the_plain_average_is_shown_wherever_the_loop_is_ranked() -> None:
    """The strongest rival was missing from the baselines table until 2026-12-27, so the page
    ranked the loop against weaker ones only."""
    import json

    analysis = _analysis()
    assert len(analysis["rivals"]) == 15 and not analysis["stale"]
    figures = json.loads((SITE.parent / "outputs" / "figures.json").read_text(encoding="utf-8"))
    assert analysis["profile_lower"] == figures["correction.count.lower_rmse.profile"]
    for profile in json.loads((SITE / "data.json").read_text(encoding="utf-8"))["profiles"]:
        assert "daily_profile" in {s["name"] for s in profile["benchmark"]["scored"]}, profile["label"]


def test_a_story_counts_promotions_and_not_only_challengers() -> None:
    """Two stories once said the model "is replaced" as often as a challenger was trained:
    21 times in Kraków, where 7 were promoted."""
    import json

    _analysis()
    for profile in json.loads((SITE / "data.json").read_text(encoding="utf-8"))["profiles"]:
        assert "is replaced" not in profile["story"], profile["story"]


def test_the_exam_is_judged_on_the_days_the_winner_served() -> None:
    """The exam chart and its sentence leave the exam week out, as the README does (D7)."""
    import json

    _analysis()
    data = json.loads((SITE / "data.json").read_text(encoding="utf-8"))
    figures = json.loads((SITE.parent / "outputs" / "figures.json").read_text(encoding="utf-8"))
    short = [g["delivered"] for p in data["profiles"] for g in p["retro"]["gate"]
             if g["weeks"] < data["method"]["gate_long_weeks"]]
    assert 100 * sum(short) / len(short) == pytest.approx(
        figures["gate.short.delivered_served"], abs=0.1)


def test_the_site_leads_with_the_figure_the_readme_leads_with() -> None:
    """Served weeks at 99% (D7, D8). Leading with the monitor-window figure again would
    contradict the README while every other check here stayed green."""
    import json

    payload = SITE / "data.json"
    if not payload.is_file():
        pytest.skip("site/data.json not built")
    figures = json.loads((SITE.parent / "outputs" / "figures.json").read_text(encoding="utf-8"))
    slugs = {"Delhi": "delhi", "Santiago": "santiago", "Kraków": "krakow",
             "Johannesburg": "joburg", "Melbourne": "melbourne", "Los Angeles": "la"}
    profiles = json.loads(payload.read_text(encoding="utf-8"))["profiles"]
    profiles = list(profiles.values()) if isinstance(profiles, dict) else profiles
    seen = 0
    for profile in profiles:
        slug, stats = slugs.get(profile["label"]), profile["stats"]
        if slug is None:
            continue
        seen += 1
        for field, key in (("retrain_acted", "served"), ("retrain_acted_lo", "served.lo"),
                           ("retrain_acted_hi", "served.hi"), ("retrain_monitored", "acted")):
            assert stats[field] == pytest.approx(figures[f"{slug}.{key}"], abs=0.1), (slug, field)
    assert seen == 6
