# DRAFT, not registered: does a model that has seen every season still need retraining?

**This is a draft.** It binds nothing until the owner fills the open choices, moves it to
`docs/registrations/` and commits it, before any test week below is fetched. No data has been fetched
for it.

## Question

Every first model here saw 8 to 11 clean weeks. Retraining then had an easy job: supply the season the
model had missed ([the correction](2026-12-27-correction.md), section 2). **If the model is given a full
year first, and told the time of year, does retraining still help?**

## Seen before writing

Every published result, and the season check on 11 cities up to 2026-07-15. The live loop also read Kraków
up to November 2026, so Kraków's test weeks are not unseen: it is reported and not counted.

## Data

- **Training:** 2024-02-01 to 2026-07-15.
- **Test:** weeks from 2026-07-16 on, which no replay here has read, scored once on a date fixed at
  registration. Reading after 2027-02-28 would cover the northern winter and the southern winter's second half.
- **Cities:** the fifteen, less Kraków, wherever the gate passes.

**Gate, checked on training weeks only:** the archive of 7-day-old forecasts and PM2.5 both cover at least
95% of the training hours. Open-Meteo says most weather models are archived
[from January 2024](https://open-meteo.com/en/docs/previous-runs-api), so this may fail in some cities. If
fewer than 10 cities pass, the study does not run.

## Arms

All use the same Ridge and the same weather inputs, on the same test hours.

| arm | fitted on | retrained |
|---|---|---|
| **full year, frozen** | all training data, plus two inputs for the time of year | never |
| **full year, refit** | the same, extended each week (expanding window) | weekly, no exam |
| **recent, refit** | the last 180 days (sliding window), as the loop does | weekly, no exam |
| **the loop** | as it ships | on alarm, with exam |
| **the daily profile** | the mean of the last 30 days for that hour | no model |

## Scoring

- **Per city:** percent less RMSE over every test hour, with a moving-block bootstrap interval. Its block
  length and level are fixed at registration from a simulation on training weeks, the choice that wrongly
  clears zero closest to 5% of the time.
- **Across cities:** the calendar test's rule. Better if at least 3 cities clear zero that way and none the
  other; mixed or not detectable otherwise.
- **Reported beside it:** the difference in µg/m³ and the seconds spent training.

## Predictions, proposed

1. The frozen full-year model beats the loop. (Moderate confidence: the season check, 9 of 11.)
2. Refitting the full-year model weekly is not shown better than leaving it frozen. (Low confidence:
   Mexico City and Dhaka may have changed for good.)
3. The daily profile still beats the loop. (High confidence: 13 of 15 on past weeks.)

**What each result would mean.** 1 and 2 both hold: retraining was mostly repairing a first model fitted on
too little, and the project should say so. 2 fails: something changes that the calendar does not explain,
and those cities are where a drift loop belongs.

## Open choices

The test's end date. Whether Kraków is left out or replaced. The simulation's settings. Permission for the
download (hourly weather and PM2.5 for about fourteen cities, from Open-Meteo).
