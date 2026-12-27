# Registration: does a model that has seen every season still need retraining?

**Registered:** 2026-12-27, to be committed by the owner before `scripts/full_year_model.py --gate` or
`--score` is run. The commit that adds this file is the evidence of that order, and the script refuses to
fetch anything without it.
**Scoring code exists at registration:** yes, with its tests, in the same commit. It has run on made-up
data and on weeks already read (below), never on a test week.

## Question

Every first model in this project saw 8 to 11 clean weeks. Retraining then had an easy job: supply the
season the model had missed ([the correction](../proposals/2026-12-27-correction.md), section 2). **If the
model first sees more than two full years, and is told the time of year, does retraining still help?**

## Seen before writing

- **Every published result**, and the season check on 11 cities up to 2026-07-15.
- **A trial of this script on weeks already read:** fitted from 2025-05-01, forecasting 2026-04-30 to
  2026-07-15, in the ten test cities whose data reach that far. In the typical city, with the
  interval defined below: the frozen seasonal model had 10.6% less error than the loop (−1.1 to +21.0, not
  shown), refitting it weekly removed 4.4% more (−1.0 to +9.5, not shown), and the daily profile had 14.3%
  less error than the loop (+2.8 to +24.5, better). That is one season, after one year of training.
- **Nothing after 2026-07-15 in any test city.** The live loop read Kraków up to November 2026, so Kraków
  is left out.

## Units and data

**The city.** Fourteen: Delhi, Santiago, Johannesburg, Melbourne, Los Angeles, Tokyo, Shanghai, São Paulo,
Mexico City, Cairo, Dhaka, Karachi, Buenos Aires, Istanbul. Same hourly source as every study here: PM2.5
from CAMS and the weather forecast issued seven days earlier, both from Open-Meteo.

| span | dates | fetched |
|---|---|---|
| **training** | 2024-02-01 to 2026-07-15 | after this file is committed, by `--gate` |
| **test** | 2026-07-16 to 2027-02-24, 32 weeks | once, from 2027-03-05, by `--score` |

**The gate,** on training hours only: a city enters if at least 95% of them are present. Open-Meteo says
most weather models are archived [from January 2024](https://open-meteo.com/en/docs/previous-runs-api), so
some cities may fail. Each training file's hash is recorded then, and scoring stops if one has changed. An
entering city whose test hours are less than 90% present is dropped and named.

## The forecasts compared

All on the same hours. Nothing reads past seven days before the week it forecasts.

| arm | fitted on | refitted |
|---|---|---|
| **frozen** | all training data up to 2026-07-09 | never |
| **expanding** | the same model, on everything so far | weekly, no exam |
| **recent** | the loop's model, on its own 180-day window | weekly, no exam |
| **loop** | the loop as it ships, starting from a model fitted on the last 180 days before the test | on alarm, with exam |
| **profile** | the mean of the last 30 days for that hour | no model |

**The seasonal model** (frozen, expanding) is the loop's Ridge with two more inputs, the time of year as a
sine and a cosine, and every input multiplied by both, so a cold day can mean something else in January than
in July. Its penalty is tuned at each fit as the loop tunes its own.

## What is scored

**In each city:** RMSE over every test hour, and the log of the ratio between two arms.
**Across cities:** the mean of those log ratios with a 95% Student interval, written as percent less error in
the typical city. The city is the unit. A comparison reads **better** or **worse** if the interval clears
zero, else **not shown**. If it also lies wholly within ±5%, it reads **about equal**.

**Why not city by city,** as the calendar test did: on made-up series, reading 32 weeks in one city cleared
zero 8% to 23% of the time with no effect, over the twelve intervals tried, and found a true 10% gain only
28% to 42% of the time. The interval across cities was checked the same way (`outputs/full_year/calibration.json`):

| truth in the made-up cities | cities move apart | cities move together as measured here |
|---|---|---|
| no effect: clears zero, either way | 4.2% | 8.9% |
| 5% less error: reads better | 33% | 37% |
| 10% less error: reads better | 81% | 79% |

So it can find a 10% gain and will often miss a 5% one. Those cities all gain the same. Where cities differ
more, as they did in the trial, the interval is wider and a gain is easier to miss.

## Predictions

The confidences are Claude's, given before any test week was fetched.

| # | prediction | comparison | fails if | confidence |
|---|---|---|---|---|
| P1 | A frozen model that has seen every season beats the loop. | frozen against loop | it does not read **better** | 60% |
| P2 | Refitting that model weekly is not shown to help. | expanding against frozen | it reads **better** | 55% |
| P3 | The daily profile still beats the loop. | profile against loop | it does not read **better** | 70% |

P2 is the question, and the least sure: the trial leaned towards refitting, mostly on Cairo and Mexico City.

**Reported, not scored:** every city's own figures with the 99% interval, in percent and µg/m³; frozen,
expanding and recent against each other; frozen against the profile; and the seasonal model without the
multiplied inputs.

## Void

Every prediction is void if fewer than 10 cities are scored.

## What each outcome would mean

| outcome | what follows |
|---|---|
| P1 and P2 hold, and P2 reads **about equal** | retraining here mostly repaired a first model fitted on too little; the README says so |
| P1 and P2 hold, P2 only **not shown** | the same for P1; whether refitting adds a little stays open, because a 5% gain is often missed |
| P2 fails | something changes that the calendar does not explain, and a drift loop has a job even after a full year |
| P1 fails | more history does not replace recent data here, and the season explanation is weaker than the correction says |
| P3 holds | the pages keep saying a plain average forecasts better than the loop |

Changing the loop stays the owner's decision, whatever the outcome.

## Limits known in advance

1. **32 weeks, not a year.** They cover the northern autumn and most of its winter. The southern cities get
   the end of winter, spring and most of summer.
2. **The average city can hide exceptions.** Mexico City and Dhaka looked like lasting change in the season
   check. Their own figures are reported and decide nothing.
3. **Cities are treated as separate.** Moving together raises the false alarm rate, as the table shows.
4. **The target is CAMS output,** not a station. Its upgrade of 2026-05-12 falls at the end of training: a
   frozen model sees eight weeks after it, so a jump there would look like a reason to refit.
5. **The archive could be revised** between the two fetches. The hashes would show it for training only.

## Addenda

**2026-12-27, after the gate and before any test week was fetched.** Nothing above was edited. This file was
committed as `249a2f5`, then `python scripts/full_year_model.py --gate` fetched the training span.

**The gate: all fourteen cities enter.** Each has all 21,504 hours from 2024-02-01 to 2026-07-15, with none
missing or repeated. Hashes are in `outputs/full_year/gate.json`, the files in `data_cache/`.

**One statement above is wrong.** "Nothing after 2026-07-15 in any test city" does not hold for Los Angeles.
Its older files run to 2026-07-20, so 120 of its 5,376 test hours had already been downloaded, and
counted in the coverage table of `2026-11-23-why-a-forecast-was-wrong.md`. The published replay, model
benchmark and season check all stop scoring by 2026-07-15, and no score using those hours was found. The
rules do not change: Los Angeles stays in, over all 32 weeks, and the write-up will say this.

**The weather archive was revised, as limit 5 allowed.** Against the older files, PM2.5 is identical in
every shared hour. In eleven cities the temperature differs by a near-constant step, 0.5 °C in Johannesburg and
0.1 to 0.2 °C elsewhere, from 2025-10-07 or the older file's start (in Shanghai, only from 2026-01-03 to
2026-02-08). Pressure moves by up to 0.3 hPa and humidity by one point in some hours. The cause is not known,
and the test file may carry another step. It would matter little:
fitted on the training hours, the frozen model's forecasts move by 0.3% to 2.6% of its RMSE for a
0.5 °C step, depending on the city.

**2026-12-27, a second note, before any test week was fetched.** Nothing above was edited. The loop is
scored on a new model from the day it wins its exam, although a forecast seven days ahead for that first week was
due before the exam was over. That favours the loop a little: on the six cities' published replays, taking
over a week later lowers its gains by at most 1.6 points (`scripts/service_lag.py`). It works against
P1 and P3, so neither can hold because of it. The rules do not change.
