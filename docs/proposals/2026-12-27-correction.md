# Proposed correction, 2026-12-27

**Status:** proposed on the branch `correction/served-weeks-and-season`. Merging it accepts the code
fixes and the wording. The owner took all five choices at the end on 2026-12-27, each as recommended, and
the same branch carries them out ([D6 to D8](../DECISIONS.md)). What follows is the proposal as it was put:
"published" means the figures before that.

## The problem in short

The project shows that a model fitted once on 8 to 11 clean weeks gets worse, and that retraining
helps in some cities. That still holds after every fix below. Three things around it do not:

1. **It is mostly the season, not a world that changed.** When the first season came back a year
   later, last year's model did as well as a weekly refit in
   9<!--fig:season.season--> of 11<!--fig:season.cities--> cities.
2. **The loop loses to something simpler.** A plain average of the last 30 days, hour by hour, had a
   lower error than the loop in 13<!--fig:correction.count.lower_rmse.profile--> of fifteen cities.
3. **The loop's remaining argument is worth seconds.** Its alarms and exam are kept for the training
   they save. Over all fifteen cities they saved
   100<!--fig:correction.seconds.saved--> processor-seconds.

One more affects how to read every table: the published 95% intervals are too narrow. On made-up data
with no effect, they reported one about 15%<!--fig:correction.interval.published.median_pct--> of the
time in the median city, where 5% was promised.

Everything here was measured on data already published on, after its results were known. It describes;
it does not test. `scripts/correction.py` (about 2 minutes) and `scripts/season_check.py` (about 1)
produce every figure.

## Fixed in the code

Each has a test that fails on the old code, except the premium's scoring, which is new code. With all
of them in, the six cities replayed through the real loop give their published premiums and intervals
to 0.1 of a point.

| what was wrong | what could happen | effect on published figures |
|---|---|---|
| One missing PM2.5 hour made a window's error undefined (`model.rmse`) | the alarm goes quiet instead of loud | none: both sources drop incomplete hours |
| A crashed cycle counted as a finished one (`heartbeat.py`, `run_scheduled.py`) | a loop that fails every week looks alive, and its lost week is never caught up | none: the live job is off |
| Coefficients and baselines were stored to six decimals (`tracking.py`) | a rebuilt model is not quite the model that served | below 0.1 of a point |
| The baseline the alarm divides by was scored on rows its penalty was tuned on (`loop.fit_for`) | the alarm's bar sits slightly too low | see below: **off by default** |

**The baseline fix** is behind `LoopConfig.baseline_tunes_apart`. Switched on, it changes the serving
model for 24<!--fig:correction.shanghai.weeks_changed--> weeks in Shanghai and
5<!--fig:correction.mexico_city.weeks_changed--> in Mexico City, none elsewhere, and
0<!--fig:correction.count.baseline_fixed_changed_reading--> of the fifteen cities change from "pays" to
"not shown" or back.

## What the measurements say

### 1. The published premium credits a new model with its own exam

A run scores the last 14 days, and runs are 7 days apart. So the first window credited to a promoted
model is half exam week: days it did not serve, on which it was picked for doing well. Scored instead
on the seven days each model really served (`src/driftloop/served.py`), against the same first model:

| | published | on the weeks served | over every hour | error, first model → loop (µg/m³) |
|---|---|---|---|---|
| Delhi | +22.8% [+11.8, +36.4]<!--fig:delhi.acted--> | +22.1% [+8.5, +36.3]<!--fig:correction.delhi.premium--> | +24.3% [+13.3, +35.1]<!--fig:correction.delhi.loop_vs_frozen--> | 66.6<!--fig:correction.delhi.rmse.frozen--> → 50.5<!--fig:correction.delhi.rmse.served--> |
| Santiago | +17.5% [+8.6, +37.2]<!--fig:santiago.acted--> | +13.5% [+7.5, +40.8]<!--fig:correction.santiago.premium--> | +31.5% [+10.5, +39.6]<!--fig:correction.santiago.loop_vs_frozen--> | 50.5<!--fig:correction.santiago.rmse.frozen--> → 34.6<!--fig:correction.santiago.rmse.served--> |
| Johannesburg | +9.7% [+4.6, +14.0]<!--fig:joburg.acted--> | +8.0% [+4.0, +12.0]<!--fig:correction.joburg.premium--> | +6.8% [+0.0, +8.8]<!--fig:correction.joburg.loop_vs_frozen--> | 43.1<!--fig:correction.joburg.rmse.frozen--> → 40.2<!--fig:correction.joburg.rmse.served--> |
| Melbourne | +5.6% [+2.0, +6.6]<!--fig:melbourne.acted--> | +4.7% [+2.8, +7.2]<!--fig:correction.melbourne.premium--> | +7.5% [+2.6, +8.9]<!--fig:correction.melbourne.loop_vs_frozen--> | 6.4<!--fig:correction.melbourne.rmse.frozen--> → 5.9<!--fig:correction.melbourne.rmse.served--> |
| Kraków | +5.7% [−14.8, +26.8]<!--fig:krakow.acted--> | +5.8% [−27.9, +24.8]<!--fig:correction.krakow.premium--> | +24.3% [+13.9, +31.3]<!--fig:correction.krakow.loop_vs_frozen--> | 34.3<!--fig:correction.krakow.rmse.frozen--> → 26.0<!--fig:correction.krakow.rmse.served--> |
| Los Angeles | −3.5% [−25.6, +3.0]<!--fig:la.acted--> | −6.7% [−34.8, +2.9]<!--fig:correction.la.premium--> | −7.3% [−22.0, +2.0]<!--fig:correction.la.loop_vs_frozen--> | 11.6<!--fig:correction.la.rmse.frozen--> → 12.5<!--fig:correction.la.rmse.served--> |

- The estimate is smaller in 12<!--fig:correction.count.smaller--> of fifteen cities, by
  under three points except in Los Angeles, Santiago and Istanbul. No city changes reading: 7<!--fig:correction.count.premium.better--> pay and
  0<!--fig:correction.count.premium.worse--> are harmed, as published.
- The middle column takes the median week; the next weighs a week by the size of its error. Kraków
  shows why both are needed: its typical week gains little, and its worst winter weeks gain a lot.
- The exam looks a little worse. Over the six cities' 28<!--fig:correction.exam.six.short.n--> short-lived
  promotions it promised +12.7%<!--fig:correction.exam.six.short.exam--> and the winners delivered
  +6.8% [+2.1, +11.2]<!--fig:correction.exam.six.short.delivered-->, where the published figure is
  +8.0% [+5.1, +11.0]<!--fig:gate.short.delivered-->. Over all fifteen cities,
  6<!--fig:correction.exam.all.long.harmful--> of the 7<!--fig:correction.exam.all.long.n--> promotions that
  served twenty weeks or more ended up worse than the model they replaced.

### 2. The test bed changes season more than it drifts

A model was fitted on May to mid-July 2025 and left alone. From November to February a weekly refit beat
it by 5% or more in 10<!--fig:season.premise--> of 11<!--fig:season.cities--> cities. When May to
mid-July came back, the refit was no better than 2% ahead in 9<!--fig:season.season--> of them, and in
the median city its advantage read −8.5%<!--fig:season.median_returned-->, so it was behind. The rule for
reading this was written before the first run, in a sibling project.

**Exceptions:** Mexico City, where the refit was still +42.5%<!--fig:season.mexico_city.returned--> ahead,
and Dhaka, +13.7%<!--fig:season.dhaka.returned-->. Those two may have changed for good.

**Limits:** one returning season of ten weeks, and refits with no alarm and no exam. Four of the six main
cities have no returned season in the data, so only Delhi and Kraków are covered.

This is a known trap. Drift in seasonal data is reported as hard to tell from the season itself
([Ramanan et al. 2021](https://arxiv.org/abs/2110.06383)); weather models fitted on one season degrade on
others ([Stanley-Clamp et al. 2026](https://arxiv.org/html/2605.22248)); and for correcting weather
forecasts, keeping the same season from several past years did better than refitting on the last 40 days
([Lang et al. 2020](https://npg.copernicus.org/articles/27/23/2020/)). No published air-quality study
comparing a frozen model with an updated one was found.

### 3. Simpler alternatives, on the same weeks

Lower error than the loop over the whole replay, out of fifteen cities:

| alternative | what it is | cities with a lower error than the loop | clear of zero |
|---|---|---|---|
| the daily profile | mean of the last 30 days for that hour, no weather | 13<!--fig:correction.count.lower_rmse.profile--> | 6<!--fig:correction.count.loop_vs_profile_all_hours.worse--> better, 1<!--fig:correction.count.loop_vs_profile_all_hours.better--> worse (Melbourne) |
| a weekly refit | the loop's own model, every week, no alarm, no exam | 13<!--fig:correction.count.lower_rmse.refit--> | 4<!--fig:correction.count.refit_vs_loop_all_hours.better--> better, 0<!--fig:correction.count.refit_vs_loop_all_hours.worse--> worse |
| the first model, re-levelled | level and scale corrected weekly, weather relation untouched | 3<!--fig:correction.count.lower_rmse.recalibrated--> | not compared |

- **The profile** is behind the skill score and the second alarm, and the first loop's page lists its error, but
  the README never says it wins. It sees recent PM2.5 and the model does not, by choice
  ([methodology](../methodology.md#the-skill-score)). That choice makes the model a good place to watch
  a loop work, and a poor way to forecast air.
- **The weekly refit** agrees with the registered calendar test, which found
  3<!--fig:calendar.refit_vs_shipped.better--> cities better and none worse on its own statistic.
- **Re-levelling** beats the untouched first model in
  8<!--fig:correction.count.recalibrated_vs_frozen_all_hours.better--> cities, but a full refit beats it in
  5<!--fig:correction.count.refit_vs_recalibrated_all_hours.better--> and loses in none. So the refit learns
  more than a new average level.

### 4. The compute the loop saves

| | models trained, fifteen cities | processor-seconds |
|---|---|---|
| the loop | 165<!--fig:correction.fits.loop--> | 42<!--fig:correction.seconds.loop--> |
| a weekly calendar | 558<!--fig:correction.fits.calendar--> | 141<!--fig:correction.seconds.calendar--> |

One fit, penalty search included, takes about 0.25<!--fig:correction.seconds.per_fit--> seconds. The
calendar's total is its number of fits times that. Not counted: fetching data, logging to MLflow, people's
time, and the risk of shipping a model nobody examined. That last one could still justify an exam, and has
never been measured here.

### 5. The intervals promise more than they keep

Series with no effect were generated with each city's length and week-to-week correlation, and the
project's interval applied to each:

| interval | wrongly clears zero, median city | worst city | of the seven cities that pay, still clear |
|---|---|---|---|
| **as published:** 95%, cube-root blocks | 14.6%<!--fig:correction.interval.published.median_pct--> | 33.2%<!--fig:correction.interval.published.max_pct--> | 7<!--fig:correction.interval.published.pays--> |
| 95%, blocks of 8 weeks | 19.1%<!--fig:correction.interval.blocks_8.median_pct--> | 54.7%<!--fig:correction.interval.blocks_8.max_pct--> | 6<!--fig:correction.interval.blocks_8.pays--> |
| **99%, cube-root blocks** | 6.8%<!--fig:correction.interval.level_99.median_pct--> | 23.6%<!--fig:correction.interval.level_99.max_pct--> | 5<!--fig:correction.interval.level_99.pays--> |
| 99%, blocks of 8 weeks | 11.1%<!--fig:correction.interval.blocks_8_level_99.median_pct--> | 47.6%<!--fig:correction.interval.blocks_8_level_99.max_pct--> | 5<!--fig:correction.interval.blocks_8_level_99.pays--> |

The 99% interval comes closest to its word. Dhaka and Karachi are the two that no longer clear. The worst
city is Santiago, with 16 weeks to resample: no setting tried makes so short a record reliable. The
made-up series are simple (each week depends on the last one only), so the real rates may differ.
Every "clear of zero" on this page uses the published interval and carries the same weakness.

## Not done here

- **No registered result was replaced.** The headline tables, the site and the dashboard changed only once
  choices 3 and 4 were taken.
- **The published report** still carries the withdrawn Los Angeles claim (see [HISTORY](../HISTORY.md)).
- **No station data.** The target is still CAMS output. Its global system was
  [upgraded](https://atmosphere.copernicus.eu/cams-global-system-gets-upgrade) on 2026-05-12, inside the data
  used here. A check in a sibling project saw no jump at that date larger than on ordinary days.
- **The number of exams** a challenger lineage has sat is still not priced ([D3](../DECISIONS.md)).
- **Serving:** `/reload` is still called by hand after a promotion.

## Choices for the owner

All five were taken as recommended on 2026-12-27.

| | choice | recommended | cost now | cost later |
|---|---|---|---|---|
| 1 | **What the project claims.** Keep "a loop that catches drift", or say "a loop measured honestly, on a test bed that mostly changes season" | the second; this branch words the README that way | wording, done | grows with every page built on the first |
| 2 | **Why the alarms and exam stay** ([D6](../DECISIONS.md) says training saved) | keep them as the thing under study, and name the weekly refit as the better default | one decision entry | none |
| 3 | **Which premium leads.** Published windows or served weeks | served weeks, at the next regeneration, old figure beside it | re-running every output and page once | the same |
| 4 | **Which interval.** 95% as now, or 99% | 99%, in the same regeneration as 3 | Dhaka and Karachi go to "not shown" | a second regeneration if done apart |
| 5 | **A full-year study:** is retraining needed once the model has seen every season? | yes, if the project continues: it is the question the season check leaves open | a data download and one registration, [written](../registrations/2026-12-27-full-year-model.md) | none; the test weeks keep accumulating |

The baseline fix can go in with 3 and 4. Alone it is not worth a regeneration.
