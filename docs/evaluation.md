# Evaluation

Whether it works, and where it does not. For how it works, see
[methodology.md](methodology.md).

## The loop as it ships now

Two settings changed on 2026-11-10, and every city was replayed again under them.

- **The model's regularisation strength is chosen at every fit**, by
  cross-validation that keeps time in order. It had been a library default
  nobody chose ([D5](DECISIONS.md)).
- **A second retrain alarm runs beside the first.** It fires when the model falls
  50% behind a plain daily profile of recent air, a comparison no promotion can
  reset ([D1](DECISIONS.md)).

What retraining is worth under that loop, week by week against the same first
model never retrained, with what this page reported before the change beside it:

| | retrains | shipped | across the replay (95%) | weeks served (99%) | until 2026-12-27 (95%) | as first shipped (95%) |
|---|---|---|---|---|---|---|
| **Delhi** | 8<!--fig:delhi.retrains--> | 6<!--fig:delhi.promotions--> | +17.9% [+9.7, +42.5]<!--fig:delhi.replay--> | **+22.1% [+7.7, +37.8]**<!--fig:delhi.served--> | +22.8% [+11.8, +36.4]<!--fig:delhi.acted--> | +49.4% [+33.7, +61.8]<!--fig:first.delhi.acted--> |
| **Santiago** | 13<!--fig:santiago.retrains--> | 7<!--fig:santiago.promotions--> | +16.9% [+0.0, +42.5]<!--fig:santiago.replay--> | **+13.5% [+3.7, +40.8]**<!--fig:santiago.served--> | +17.5% [+8.6, +37.2]<!--fig:santiago.acted--> | +17.3% [+9.0, +37.0]<!--fig:first.santiago.acted--> |
| **Johannesburg** | 12<!--fig:joburg.retrains--> | 3<!--fig:joburg.promotions--> | +0.0% [−0.0, +14.2]<!--fig:joburg.replay--> | **+8.0% [+4.0, +12.0]**<!--fig:joburg.served--> | +9.7% [+4.6, +14.0]<!--fig:joburg.acted--> | +14.9% [+8.7, +21.4]<!--fig:first.joburg.acted--> |
| **Melbourne** | 9<!--fig:melbourne.retrains--> | 4<!--fig:melbourne.promotions--> | +0.9% [−2.8, +9.2]<!--fig:melbourne.replay--> | **+4.7% [+1.5, +7.2]**<!--fig:melbourne.served--> | +5.6% [+2.0, +6.6]<!--fig:melbourne.acted--> | +1.2% [−0.6, +3.0]<!--fig:first.melbourne.acted--> |
| **Kraków** | 21<!--fig:krakow.retrains--> | 7<!--fig:krakow.promotions--> | −0.2% [−57.0, +35.0]<!--fig:krakow.replay--> | +5.8% [−75.9, +26.6]<!--fig:krakow.served--> | +5.7% [−14.8, +26.8]<!--fig:krakow.acted--> | +6.5% [−15.3, +27.5]<!--fig:first.krakow.acted--> |
| **Los Angeles** | 7<!--fig:la.retrains--> | 5<!--fig:la.promotions--> | −3.0% [−27.0, +6.2]<!--fig:la.replay--> | −6.7% [−36.3, +3.2]<!--fig:la.served--> | −3.5% [−25.6, +3.0]<!--fig:la.acted--> | −13.4% [−36.9, −3.8]<!--fig:first.la.acted--> |

Bold where the interval excludes zero. Four cities show a gain, Kraków and Los
Angeles show nothing measurable, and no city shows a harm. **The headline is scored on the
weeks each model served**, at 99% ([D7 and D8](DECISIONS.md)). The column beside it scores the
same loop on 14-day windows, the first of which is half the new model's own exam week. The
registered tests below keep those windows and their 95%. The replay reproduces
the `fixed` arm of the [side-by-side run](#the-loop-as-it-ships-now-against-the-loop-as-it-first-shipped)
to the decimal, which is also where the two configurations are compared in full
and where Melbourne's move from nothing to a small gain is read with caution.

The promotion exam, re-scored under the same loop: across
28<!--fig:gate.short.n--> promotions that served under twenty weeks it promised
+12.7% [+10.2, +15.5]<!--fig:gate.short.exam--> and delivered
+6.8% [+0.4, +12.4]<!--fig:gate.short.delivered_served--> on the weeks they served (99%), and
5<!--fig:correction.exam.six.short.harmful--> of them left their city worse off. Counting the exam
week, as this page did until 2026-12-27, it reads +8.0% [+5.1, +11.0]<!--fig:gate.short.delivered-->
(95%) and 2<!--fig:gate.short.harmful-->. Under the first loop it was 25<!--fig:first.gate.short.n-->
promotions and none harmful, so "no short-serving promotion ever hurt" is a
sentence this page can no longer write. The 2<!--fig:gate.long.n--> models that served
twenty weeks or more both ended up worse than the model they replaced.

## The five fixes and the model ablation, on the loop as it ships

Run on 2026-11-10: each sweep script at its default `--loop shipped`,
`scripts/ablate_model.py`, and `scripts/score_fixes.py` to read them all under one rule. Ten
predictions, that rule, and what each outcome would decide were written before any replay,
in [the registration](registrations/2026-11-10-fixes-on-the-loop-as-shipped.md). The file was
not committed before the runs, so its own date is the only evidence of that order.

The question is about the method more than about the cities. The first run concluded that no
rule about when the loop retrains, or how hard it judges, can repair it, and that one such
rule does harm. It reached that on a loop whose model sat at a default penalty. A badly set
model leaves more for any retrain to recover, so every fix that changes which retrains happen
was being measured against an inflated stake.

The instrument held. In all five sweeps the arm that is the shipped loop reproduces the six
published premiums to one decimal, 30 checks of 30, and the ablation's shipped arm matches
them to two.

### Which verdicts repeated

The rule was fixed before the run: a setting counts for or against a fix only where its
interval clears zero, in the same direction, in two cities. Both runs are read under it
here, so the first run is held to the stricter standard as well.

| the fix | on the loop as first shipped | on the loop as it ships |
|---|---|---|
| second retrain alarm | harmful one notch above the cautious setting (Kraków, Delhi), a gain at the most aggressive (Los Angeles, Santiago), one city at the cautious one | no setting reaches two cities |
| longer exam | nothing: 0 of 18 intervals clear zero | nothing: 0 of 18 |
| re-certification | nothing: 3 of 11 clear zero, each in a single city | nothing: 1 of 12 |
| confidence-aware gate | harmful at 0.90 and 0.95 (Kraków, Delhi) | nothing: Santiago alone |
| rollback | nothing: 1 of 7 | nothing: 0 of 5 |

Across the five sweeps the first loop produced 55 intervals, 15 of them clear of zero. The
loop as it ships produced 59, and 6 are.

**No fix improves accuracy on the loop that ships.** Four mechanisms that change when an exam
is sat or how it is judged, and a fifth that adds an alarm, were replayed on two differently
set loops. On this one no setting of any of them meets the rule on the positive side. On the
first loop one did, the second alarm at its most aggressive setting, and that did not repeat:
Santiago's share of it now reads +3.0% [−0.0, +6.5]<!--fig:floor.santiago.+0.00.acted-->.

**The harm did not repeat.** On the first loop the confidence-aware gate at 0.95 cost Kraków
−2.8% [−3.8, −1.8]<!--fig:first.confidence.krakow.0.95.acted--> and Delhi
−3.9% [−6.0, −0.7]<!--fig:first.confidence.delhi.0.95.acted-->. On the loop as it ships those
read −2.1% [−4.0, +3.9]<!--fig:confidence.krakow.0.95.acted--> and
+0.4% [−0.9, +1.5]<!--fig:confidence.delhi.0.95.acted-->, and the only city clear of zero is
Santiago, at −2.5% [−3.4, −1.0]<!--fig:confidence.santiago.0.95.acted-->.

The first run explained that harm as a property of any procedure that retries: a harder exam
buys more attempts, and whichever challenger finally passes did so on a rarer piece of luck.
Its evidence was the gap between what the exam promised and what the winner delivered, which
widened under the strict gate in four of six cities. On the loop as it ships it widens in
three and narrows in three. So the explanation remains a fair account of the first loop and
is not demonstrated on this one. What both loops do show is the over-promise itself: winners
that served under twenty weeks delivered +9.8%<!--fig:first.gate.short.delivered--> against a
promised +12.4%<!--fig:first.gate.short.exam--> on the first loop, and
+8.0%<!--fig:gate.short.delivered--> against +12.7%<!--fig:gate.short.exam--> on this one.

**The accuracy gain the second alarm was adopted on did not repeat.** This sweep switches
the alarm on by itself, on a loop that already tunes its model, which the side-by-side run
could not do. At the shipped setting it improves Los Angeles by
+6.6% [−1.1, +9.3]<!--fig:floor.la.-0.50.acted--> over the 22<!--fig:floor.la.-0.50.differing--> weeks
it changed the serving model, against +11.8% [+2.1, +17.2]<!--fig:first.floor.la.-0.50.acted--> on
the first loop. The interval now reaches below zero.

What the alarm does without any statistics is bound how long the loop can go deaf. With it
off, the tuned loop cannot fire for 35<!--fig:floor.la.off.silence--> of Los Angeles's
36<!--fig:la.weeks--> weeks and for 30<!--fig:floor.krakow.off.silence--> of Kraków's
48<!--fig:krakow.weeks-->. With it on those silences are 16<!--fig:floor.la.-0.50.silence--> and
22<!--fig:floor.krakow.-0.50.silence-->, and nothing changes in the other four cities. So the
alarm is a bound on silence, shown on both loops, and an accuracy gain shown on one. The
decision to ship it was taken on both, reopened on this result, and confirmed on the first
ground alone: it stays on as a bound on silence, with no claim about accuracy
([D1](DECISIONS.md)).

One notch more aggressive it still costs: Kraków loses
−20.1% [−47.5, −5.5]<!--fig:floor.krakow.-0.25.acted--> in the weeks the alarm acts, against
−24.0% [−39.4, −5.5]<!--fig:first.floor.krakow.-0.25.acted--> before.

### The ten predictions

| # | predicted | what happened |
|---|---|---|
| P1 | the alarm at −0.5 improves Los Angeles by itself | **failed**: the interval covers zero |
| P2 | at −0.5 it harms no city | held: one week differs in Kraków, none elsewhere but Los Angeles |
| P3 | the aggressive settings still cost a city | held: Kraków at −0.25 |
| P4 | a longer exam changes nothing measurable | held: 0 of 18 |
| P5 | re-certification trains more and buys no accuracy | held: one city clears zero, Los Angeles at 35 days, +17.0% [+8.3, +21.9]<!--fig:recertify.la.35d.acted--> over 9 weeks |
| P6 | the confidence-aware gate is still harmful | held as worded, **not under the two-city rule** |
| P7 | the stricter gate still widens the promised-to-delivered gap | not failed, and not supported: wider in three cities, narrower in three |
| P8 | rollback does no harm and shows no gain | held: 0 of 5 |
| P9 | Delhi's premium survives a tuned tree, below the Ridge's | held |
| P10 | Los Angeles shows no measurable effect under either tuned model | held |

P6 was written as "at least two arm-and-city pairs clear zero as a harm, and none as a gain".
Santiago at 0.90 and Santiago at 0.95 satisfy it. Those two settings blocked the same
promotions and produced the same replay, so they are one result counted twice, and the
prediction's wording was too weak to mean what it was meant to. The table above reads the
gate under the two-city rule that the same registration fixed for verdicts.

Seven predictions held outright. The three that did not are the three the registration
marked as least sure, and two of them are the two the method claim rested on.

### The model ablation

Delhi and Los Angeles, replayed under the Ridge as it ships and under two models tuned once
on the first training window with the same splitter and folds. The second alarm is on in
every arm.

| | Ridge, as shipped | Ridge, tuned once | tree, tuned once | median error, Ridge tuned once → tree |
|---|---|---|---|---|
| **Delhi** | +22.8% [+11.8, +36.4]<!--fig:ablation.delhi.ridge--> | +21.1% [+14.7, +36.7]<!--fig:ablation.delhi.ridge_tuned--> | **+13.4% [+8.0, +27.0]**<!--fig:ablation.delhi.gbm_tuned--> | 39.72<!--fig:ablation.delhi.ridge_tuned.rmse--> → 38.68<!--fig:ablation.delhi.gbm_tuned.rmse--> |
| **Los Angeles** | −3.5% [−25.6, +3.0]<!--fig:ablation.la.ridge--> | −4.6% [−26.2, +1.7]<!--fig:ablation.la.ridge_tuned--> | −2.7% [−13.2, +5.6]<!--fig:ablation.la.gbm_tuned--> | 10.57<!--fig:ablation.la.ridge_tuned.rmse--> → 10.50<!--fig:ablation.la.gbm_tuned.rmse--> |

Both validity checks pass. The shipped arm reproduces the published premiums, and the tree
is the better model in both cities, by 1.04 µg/m³ in Delhi and by 0.07 in Los Angeles. The
second margin is thin enough that the Los Angeles comparison should carry little weight.

Delhi's premium stays clear of zero under a model that can bend, and is smaller. Week for
week over the 37<!--fig:ablation.delhi.shared_weeks--> weeks both models retrained, the tree
gives up 6.8 points [5.7, 10.4]<!--fig:ablation.delhi.ridge_minus_gbm--> of premium, where on
the first loop it gave up 13.9 points [8.0, 16.7]<!--fig:first.ablation.delhi.ridge_minus_gbm-->.
So on this loop roughly a third of what retraining earns in Delhi goes when the model can bend,
and the rest survives the change of model. Los Angeles shows no measurable effect under any arm.

**This does not rule the season out.** Both kinds of model start from the same 8 to 11 clean
weeks, so neither has seen the dirty season it runs into, and neither is told the month. What
survives the tree can still be a refit supplying a season the first model lacked, rather than a
lasting change. Separating the two needs a model that has seen a full year, which was not run.
Until 2026-12-27 this section said the first third was "a straight line being refitted to a
season", and the README that the gain was not one.

### What the re-run says about measuring a loop

A default setting in the model did more than double the headline. It also enlarged the
effects measured on top of that model. On the tuned loop the gate's harm falls from two
cities to one, the alarm's gain in Los Angeles roughly halves and loses its interval, the
share of Delhi's premium that a flexible model absorbs halves, and the count of intervals
clear of zero falls from 15 of 55 to 6 of 59. Each is one comparison on six cities, so this
is a pattern noticed after the results and not a tested claim. As a working rule it is cheap:
an experiment on a control loop inherits whatever is wrong with the model inside it, so the
model is tuned before the loop is measured.

### Limits of the re-run

The same six cities carry both runs. Two runs agreeing shows a verdict survives a change of
loop, and says nothing about a seventh city. Only the second alarm has since been taken to
new cities, in the next section.

The design is small. Each city carries about 2 to 10 independent observations, the intervals
are not corrected for one another, and a percentile interval on that few units is narrower
than its label. "Nothing" in the table means not detectable at this size. The first run's
intervals were about 1 to 9 points wide on each side, and an effect smaller than that would
not have been seen in either run.

The two-city rule is new. It was fixed before this run and after the first, and it is
stricter than the case-by-case reading the first run was given.

The tree is tuned once and the shipped Ridge at every fit, which is why the ablation compares
the two tuned-once arms with each other.

## The second alarm, on cities the study had not used

Run on 2026-11-11 with `python scripts/held_out_cities.py`. The candidate cities and their
order, the rule for their replay windows, which of them are tested, and four predictions were
fixed in [the registration](registrations/2026-11-10-second-alarm-on-held-out-cities.md), and
committed as `6d8f993` before any of their data was fetched. It is the first result in this
project measured on cities it was not found on.

Twelve large cities outside the six countries were listed in a fixed order. They were taken
one at a time with the alarm off, until two turned up whose first alarm goes deaf: at least
ten quiet weeks in a row, and at least three quiet weeks with the model 50% behind the daily
profile. Nine were walked before the second such city appeared, none was dropped for missing
data, and all nine then ran with the alarm on at −0.5. Each city's first model trains on its
cleanest 75 days between July and November 2025, by rule.

| | weekly runs | longest silence, alarm off → on | weeks the alarm changed the serving model | week by week, on against off |
|---|---|---|---|---|
| Tokyo | 47<!--fig:heldout.tokyo.runs--> | 30<!--fig:heldout.tokyo.off.silence--> → 25<!--fig:heldout.tokyo.on.silence--> | 4<!--fig:heldout.tokyo.changed--> | +7.3% [+6.5, +10.9]<!--fig:heldout.tokyo.acted--> |
| Shanghai | 47<!--fig:heldout.shanghai.runs--> | 25<!--fig:heldout.shanghai.off.silence--> → 23<!--fig:heldout.shanghai.on.silence--> | 1<!--fig:heldout.shanghai.changed--> | one week, no interval |
| São Paulo | 31<!--fig:heldout.sao_paulo.runs--> | 14<!--fig:heldout.sao_paulo.off.silence--> → 14<!--fig:heldout.sao_paulo.on.silence--> | 0<!--fig:heldout.sao_paulo.changed--> | identical |
| Mexico City | 31<!--fig:heldout.mexico_city.runs--> | 25<!--fig:heldout.mexico_city.off.silence--> → 25<!--fig:heldout.mexico_city.on.silence--> | 0<!--fig:heldout.mexico_city.changed--> | identical |
| **Cairo** | 34<!--fig:heldout.cairo.runs--> | 19<!--fig:heldout.cairo.off.silence--> → 13<!--fig:heldout.cairo.on.silence--> | 4<!--fig:heldout.cairo.changed--> | −4.5% [−7.2, +1.0]<!--fig:heldout.cairo.acted--> |
| Dhaka | 43<!--fig:heldout.dhaka.runs--> | 32<!--fig:heldout.dhaka.off.silence--> → 18<!--fig:heldout.dhaka.on.silence--> | 28<!--fig:heldout.dhaka.changed--> | −6.0% [−19.0, +9.2]<!--fig:heldout.dhaka.acted--> |
| Karachi | 38<!--fig:heldout.karachi.runs--> | 34<!--fig:heldout.karachi.off.silence--> → 34<!--fig:heldout.karachi.on.silence--> | 0<!--fig:heldout.karachi.changed--> | identical |
| Buenos Aires | 35<!--fig:heldout.buenos_aires.runs--> | 21<!--fig:heldout.buenos_aires.off.silence--> → 21<!--fig:heldout.buenos_aires.on.silence--> | 0<!--fig:heldout.buenos_aires.changed--> | identical |
| **Istanbul** | 44<!--fig:heldout.istanbul.runs--> | 22<!--fig:heldout.istanbul.off.silence--> → 15<!--fig:heldout.istanbul.on.silence--> | 6<!--fig:heldout.istanbul.changed--> | +8.8% [−1.4, +11.1]<!--fig:heldout.istanbul.acted--> |

Bold marks the two cities with a deaf first alarm, which carry the predictions about a gain.
The instrument check passed first: Los Angeles comes out deaf and Santiago does not, and Los
Angeles's alarm-on arm reproduces its published premium.

| # | predicted | what happened |
|---|---|---|
| H1 | the alarm harms no city walked | held: no interval clears zero on the negative side |
| H2 | it shortens the longest silence in each city with a deaf first alarm | held: 19 → 13 weeks in Cairo, 22 → 15 in Istanbul |
| H3 | the gain does not reach the standard for a claim | held: neither of the two clears zero |
| H4 | the direction is positive in both | **failed**: Cairo's is negative |

**The bound on silence carries over.** In the five cities where the alarm fired at all, the
longest silence is shorter in every one, and in none of the nine is it longer. That is the one
thing the pages claim for the alarm, and it now holds on nine cities it was never tuned on.

**The accuracy gain does not.** The alarm's effect on accuracy has no consistent sign. Three
point estimates are positive and two are negative, and the only city where it changed many
weeks is one of the negative ones: Dhaka, over 28<!--fig:heldout.dhaka.changed--> weeks, at
−6.0% [−19.0, +9.2]<!--fig:heldout.dhaka.acted-->, with its median error over the replay rising from
24.52<!--fig:heldout.dhaka.off.rmse--> to 26.45<!--fig:heldout.dhaka.on.rmse--> µg/m³. That interval covers zero, so it is not a
harm shown. It is also not nothing: the registration set a city harmed at −0.5 as the
evidence that would switch the alarm off, and the largest sample here leans that way. Under
the outcome table written beforehand, H4 failing means the gain once seen in Los Angeles is
described from now on as an observation on the first loop, and not as something the alarm
does.

Tokyo clears zero on the positive side. It is not one of the two cities the gain was
registered on, it rests on 4<!--fig:heldout.tokyo.changed--> changed weeks where the registration asked for five
before reading an interval, and it is one of five intervals read without correction. It is
reported and not counted.

**A long silence is not always a fault.** Karachi's first alarm is quiet for
34<!--fig:heldout.karachi.off.silence--> of 38<!--fig:heldout.karachi.runs--> weeks and Mexico City's for 25<!--fig:heldout.mexico_city.off.silence--> of
31<!--fig:heldout.mexico_city.runs-->, and in neither did the model fall 50% behind the daily profile in a quiet
week, so the second alarm never fired. The six-city write-up below reads every long silence
as an alarm gone deaf. On these two the model was simply never bad enough, by the second
alarm's own yardstick, to need replacing.

**The rule that picked the two test cities guessed badly.** It counted, with the alarm off,
the quiet weeks in which the alarm would have fired. Dhaka had one such week and the alarm
went on to change 28. Cairo had six and it changed four. One early promotion sends a replay
down a different path, so the number of weeks an alarm is eligible to fire does not predict
how far the two arms end up apart. The rule could not leak the outcome, since it reads only
the alarm-off arm. It did put the gain test on two cities with 4 and 6 changed weeks and left
out the one city that could have carried it.

### Limits of the held-out test

Twelve candidates listed from memory are not a sample of the world's cities. They are cities
nobody had looked at when the rule was written.

Each city holds about 2 to 10 independent observations and five intervals are read without
correction, so a real effect of a few percent in either direction would usually be missed. The
accuracy result is "not shown, in either direction".

The replay windows were set by a rule and the six cities' were picked by hand, so the new
cities are not replayed exactly as the six were. A window chosen as the cleanest stretch
between July and November also suits the northern cities better than São Paulo or Buenos
Aires.

## What retraining is worth on the same nine cities

Run on 2026-11-11 with `python scripts/held_out_premium.py`. The question, how each city is
read, the predictor and two predictions were fixed in
[the registration](registrations/2026-11-11-premium-on-held-out-cities.md), committed as
`b69c755` before any interval or swing was computed. The point estimates had already been
seen, because the alarm test above stored them, and the registration says so.

Each city replays the loop as it ships on the windows the alarm test used, and is compared week
by week with its first model, never retrained, as in the six-city table. Retraining **pays** in a
city when that interval is above zero. The predictor is the city's **seasonal swing**: its
highest monthly mean PM2.5 divided by its lowest, over May 2024 to April 2025, a year that ends
before any city trains or is scored. A city was predicted to pay if its swing was at least that
of the least seasonal of the four cities among the six where retraining pays. Before any held-out
interval was read, Delhi and Los Angeles reproduced their published intervals through the same
code, and each of the nine reproduced its stored point estimate.

| | swing, 2024-25 | weeks served by a retrained model | week by week, against the first model |
|---|---|---|---|
| Dhaka | 6.9<!--fig:heldout.dhaka.swing-->× | 41<!--fig:heldout.dhaka.premium.n--> | **+25.6% [+4.6, +47.9]**<!--fig:heldout.dhaka.premium--> |
| Istanbul | 4.0<!--fig:heldout.istanbul.swing-->× | 39<!--fig:heldout.istanbul.premium.n--> | +21.4% [−7.9, +26.6]<!--fig:heldout.istanbul.premium--> |
| Shanghai | 3.2<!--fig:heldout.shanghai.swing-->× | 46<!--fig:heldout.shanghai.premium.n--> | −2.3% [−11.7, +5.6]<!--fig:heldout.shanghai.premium--> |
| São Paulo | 2.4<!--fig:heldout.sao_paulo.swing-->× | 8<!--fig:heldout.sao_paulo.premium.n--> | −0.1% [−3.5, +2.2]<!--fig:heldout.sao_paulo.premium--> |
| Karachi | 2.4<!--fig:heldout.karachi.swing-->× | 37<!--fig:heldout.karachi.premium.n--> | **+22.1% [+8.1, +34.2]**<!--fig:heldout.karachi.premium--> |
| Tokyo | 2.1<!--fig:heldout.tokyo.swing-->× | 46<!--fig:heldout.tokyo.premium.n--> | **+3.2% [+1.4, +10.8]**<!--fig:heldout.tokyo.premium--> |
| Mexico City | 2.1<!--fig:heldout.mexico_city.swing-->× | 30<!--fig:heldout.mexico_city.premium.n--> | −3.9% [−12.2, +1.9]<!--fig:heldout.mexico_city.premium--> |
| Buenos Aires | 2.0<!--fig:heldout.buenos_aires.swing-->× | 34<!--fig:heldout.buenos_aires.premium.n--> | −1.6% [−10.8, +1.5]<!--fig:heldout.buenos_aires.premium--> |
| Cairo | 2.0<!--fig:heldout.cairo.swing-->× | 31<!--fig:heldout.cairo.premium.n--> | +6.4% [−49.6, +16.2]<!--fig:heldout.cairo.premium--> |

Bold where the interval excludes zero.

| # | predicted | what happened |
|---|---|---|
| P1 | the swing sorts the nine into the cities where retraining pays and the rest | **failed**: 3<!--fig:heldout.p1.correct--> of 9 sorted right |
| P2 | retraining harms no held-out city | held: no interval is below zero |

**Retraining paid in 3<!--fig:heldout.p1.pays--> of the nine and harmed none, and the swing did not
say which in advance.** Under the outcome table written beforehand, "retraining pays where the
season is strong" is now a finding about the six cities it was found on, and it did not carry over
to new ones. Seeing the point estimates first could only have helped the prediction pass, so the
failure stands as scored.

**The threshold failed before it reached the nine.** Melbourne pays, and its swing over 2024-25
was 1.4<!--fig:swing.melbourne-->×, so every one of the nine sat above the line and the prediction was
"all nine pay". A rule that predicts the same thing everywhere cannot sort: labels handed out at
random would have done as well every time (chance 1.0<!--fig:heldout.p1.chance-->). Across the nine, the
swing and the point premium rank together only loosely, at a correlation of
+0.42<!--fig:heldout.spearman-->, which is reported and not scored.

**What this says about measuring the loop.** Two parts of the design did not hold. A threshold set
by the weakest of four cities is set by one city, here the one whose gain this page already reads
with caution. And a city's swing in one year does not fix it in the next: Melbourne's air swings
about 3× over its replay and 1.4× the year before. The season may still be what matters; this test
cannot show it, and a repeat should measure the predictor on a year it can trust and score it
without a cut-off.

The limits are those of the alarm test above, plus one: the predictor was chosen by someone who
had seen the point estimates. Each city carries about 2 to 11 independent observations, so a city
where retraining is worth a few percent will usually read as nothing measurable.

## The loop against retraining on a calendar

Run on 2026-11-15 with `python scripts/calendar_baseline.py`. The arms, how each city is read,
the rule across cities and four predictions were fixed in
[the registration](registrations/2026-11-15-calendar-retraining-baseline.md), committed as
`a989c6a` before either weekly arm had been run anywhere.

Every result above compares the loop with its first model never retrained. That shows retraining
is worth something, but not that the loop's machinery is: the alarms that decide when to retrain,
and the exam that decides whether to ship. This test puts the loop beside two calendars, on all
fifteen cities, each starting from the same first model:

- **weekly exam:** a challenger every week, which sits the usual exam;
- **weekly refit:** a challenger every week, always shipped.

Each cell compares two arms on the weeks where their forecast errors differ, as the five-fix
table does, and a positive value means the first-named arm forecast better. An arm wins or loses
overall only when three or more cities clear zero its way and none the other. Before any
comparison was read, all fifteen shipped arms reproduced the published figures, and both weekly
arms trained on every run.

| | models trained, shipped → weekly | weekly refit against shipped | weekly exam against weekly refit |
|---|---|---|---|
| Delhi | 8<!--fig:calendar.delhi.shipped.retrains--> → 39<!--fig:calendar.delhi.refit.retrains--> | +1.9% [−11.5, +7.7]<!--fig:calendar.delhi.refit_vs_shipped--> | −0.2% [−3.7, +2.4]<!--fig:calendar.delhi.exam_vs_refit--> |
| Santiago | 13<!--fig:calendar.santiago.shipped.retrains--> → 21<!--fig:calendar.santiago.refit.retrains--> | +5.5% [−0.1, +7.1]<!--fig:calendar.santiago.refit_vs_shipped--> | **−0.6% [−3.8, −0.2]**<!--fig:calendar.santiago.exam_vs_refit--> |
| Kraków | 21<!--fig:calendar.krakow.shipped.retrains--> → 48<!--fig:calendar.krakow.refit.retrains--> | −0.2% [−18.0, +2.5]<!--fig:calendar.krakow.refit_vs_shipped--> | +0.5% [−2.0, +5.4]<!--fig:calendar.krakow.exam_vs_refit--> |
| Johannesburg | 12<!--fig:calendar.joburg.shipped.retrains--> → 19<!--fig:calendar.joburg.refit.retrains--> | +0.7% [−0.1, +1.8]<!--fig:calendar.joburg.refit_vs_shipped--> | −0.7% [−1.8, +0.1]<!--fig:calendar.joburg.exam_vs_refit--> |
| Melbourne | 9<!--fig:calendar.melbourne.shipped.retrains--> → 30<!--fig:calendar.melbourne.refit.retrains--> | +1.2% [−0.6, +2.1]<!--fig:calendar.melbourne.refit_vs_shipped--> | −0.5% [−1.1, +0.8]<!--fig:calendar.melbourne.exam_vs_refit--> |
| Los Angeles | 7<!--fig:calendar.la.shipped.retrains--> → 36<!--fig:calendar.la.refit.retrains--> | +0.8% [−0.6, +6.6]<!--fig:calendar.la.refit_vs_shipped--> | −0.5% [−0.7, +1.9]<!--fig:calendar.la.exam_vs_refit--> |
| Tokyo | 7<!--fig:calendar.tokyo.shipped.retrains--> → 47<!--fig:calendar.tokyo.refit.retrains--> | +1.3% [−0.1, +2.7]<!--fig:calendar.tokyo.refit_vs_shipped--> | −1.0% [−1.3, +0.1]<!--fig:calendar.tokyo.exam_vs_refit--> |
| Shanghai | 8<!--fig:calendar.shanghai.shipped.retrains--> → 47<!--fig:calendar.shanghai.refit.retrains--> | +2.3% [−1.8, +5.2]<!--fig:calendar.shanghai.refit_vs_shipped--> | +0.2% [−0.9, +3.1]<!--fig:calendar.shanghai.exam_vs_refit--> |
| São Paulo | 10<!--fig:calendar.sao_paulo.shipped.retrains--> → 31<!--fig:calendar.sao_paulo.refit.retrains--> | −0.5% [−2.8, +5.7]<!--fig:calendar.sao_paulo.refit_vs_shipped--> | −0.2% [−2.0, +2.7]<!--fig:calendar.sao_paulo.exam_vs_refit--> |
| Mexico City | 2<!--fig:calendar.mexico_city.shipped.retrains--> → 31<!--fig:calendar.mexico_city.refit.retrains--> | +1.7% [−2.1, +6.1]<!--fig:calendar.mexico_city.refit_vs_shipped--> | −0.3% [−1.4, +2.8]<!--fig:calendar.mexico_city.exam_vs_refit--> |
| Cairo | 15<!--fig:calendar.cairo.shipped.retrains--> → 34<!--fig:calendar.cairo.refit.retrains--> | +1.2% [−1.1, +4.3]<!--fig:calendar.cairo.refit_vs_shipped--> | **−1.1% [−2.3, −0.2]**<!--fig:calendar.cairo.exam_vs_refit--> |
| Dhaka | 13<!--fig:calendar.dhaka.shipped.retrains--> → 43<!--fig:calendar.dhaka.refit.retrains--> | **+2.5% [+1.2, +8.2]**<!--fig:calendar.dhaka.refit_vs_shipped--> | **−2.1% [−2.6, −0.9]**<!--fig:calendar.dhaka.exam_vs_refit--> |
| Karachi | 3<!--fig:calendar.karachi.shipped.retrains--> → 38<!--fig:calendar.karachi.refit.retrains--> | −2.7% [−14.2, +8.8]<!--fig:calendar.karachi.refit_vs_shipped--> | −1.1% [−2.8, +2.8]<!--fig:calendar.karachi.exam_vs_refit--> |
| Buenos Aires | 7<!--fig:calendar.buenos_aires.shipped.retrains--> → 35<!--fig:calendar.buenos_aires.refit.retrains--> | **+3.1% [+0.9, +13.5]**<!--fig:calendar.buenos_aires.refit_vs_shipped--> | **−1.0% [−1.7, −0.3]**<!--fig:calendar.buenos_aires.exam_vs_refit--> |
| Istanbul | 15<!--fig:calendar.istanbul.shipped.retrains--> → 44<!--fig:calendar.istanbul.refit.retrains--> | **+4.8% [+1.7, +7.3]**<!--fig:calendar.istanbul.refit_vs_shipped--> | +0.6% [−1.8, +2.6]<!--fig:calendar.istanbul.exam_vs_refit--> |

The first six are the cities every setting was chosen on, the other nine the held-out cities.
Bold where the interval excludes zero.

| # | predicted | what happened |
|---|---|---|
| P1 | sitting the exam every week does not beat the shipped loop | held: 1<!--fig:calendar.exam_vs_shipped.better--> city better, 0<!--fig:calendar.exam_vs_shipped.worse--> worse |
| P2 | the shipped loop does not beat a blind weekly refit | held, and the other way: the refit is **better** in 3<!--fig:calendar.refit_vs_shipped.better--> cities, worse in 0<!--fig:calendar.refit_vs_shipped.worse--> |
| P3 | under a weekly calendar the exam does no measurable harm | **failed**: worse in 4<!--fig:calendar.exam_vs_refit.worse--> cities, better in 0<!--fig:calendar.exam_vs_refit.better--> |
| P4 | the exam turns most weekly challengers away | held: it promoted in half its runs or more in 0<!--fig:calendar.p4.half_or_more--> cities |

**Retraining pays, and the loop's alarms and exam are not shown to be why.** Training a new model
every week and shipping it without an exam was measurably worse than the loop in no city, and
measurably better in Dhaka, Buenos Aires and Istanbul. Under the outcome table written beforehand, the case
for the machinery is no longer accuracy. What it still buys is cost: the shipped loop trains 2 to
21 models per city where the calendar trains 19 to 48.

**Under a calendar the exam costs a little.** Where it turned a weekly challenger away, the model
it kept did slightly worse than the challenger would have, by 0.6 to 2.1 points in four cities.
The registration reads this as the exam picking lucky winners. A second reading fits as well: a
rejected challenger leaves an older model serving, and on a weekly cadence the older model is the
one more likely to be out of date. This run cannot tell the two apart.

**Counted over every week, none of the seven clears zero.** Every comparison above counts only
the weeks where the two forecasts differ, as the registration set. In the other weeks both arms
served the very same model: the first week, and each week after the arm that retrains less
shipped a new one, since the weekly arm trained that same model too. Counted over every week,
those ties included, each figure moves toward zero and every interval reaches it.

| City | Comparison | Weeks that differ | Over those weeks | Over every week |
|---|---|---|---|---|
| Dhaka | weekly refit against shipped | 34<!--fig:calendar.dhaka.refit_vs_shipped.differing--> of 43<!--fig:calendar.dhaka.shipped.runs--> | +2.5% [+1.2, +8.2]<!--fig:calendar.dhaka.refit_vs_shipped--> | +1.6% [0.0, +5.1]<!--fig:calendar.dhaka.refit_vs_shipped.all_weeks--> |
| Buenos Aires | weekly refit against shipped | 30<!--fig:calendar.buenos_aires.refit_vs_shipped.differing--> of 35<!--fig:calendar.buenos_aires.shipped.runs--> | +3.1% [+0.9, +13.5]<!--fig:calendar.buenos_aires.refit_vs_shipped--> | +1.6% [0.0, +10.0]<!--fig:calendar.buenos_aires.refit_vs_shipped.all_weeks--> |
| Istanbul | weekly refit against shipped | 34<!--fig:calendar.istanbul.refit_vs_shipped.differing--> of 44<!--fig:calendar.istanbul.shipped.runs--> | +4.8% [+1.7, +7.3]<!--fig:calendar.istanbul.refit_vs_shipped--> | +2.0% [0.0, +4.9]<!--fig:calendar.istanbul.refit_vs_shipped.all_weeks--> |
| Santiago | weekly exam against weekly refit | 12<!--fig:calendar.santiago.exam_vs_refit.differing--> of 21<!--fig:calendar.santiago.shipped.runs--> | −0.6% [−3.8, −0.2]<!--fig:calendar.santiago.exam_vs_refit--> | 0.0% [−0.3, 0.0]<!--fig:calendar.santiago.exam_vs_refit.all_weeks--> |
| Cairo | weekly exam against weekly refit | 25<!--fig:calendar.cairo.exam_vs_refit.differing--> of 34<!--fig:calendar.cairo.shipped.runs--> | −1.1% [−2.3, −0.2]<!--fig:calendar.cairo.exam_vs_refit--> | −0.3% [−1.1, 0.0]<!--fig:calendar.cairo.exam_vs_refit.all_weeks--> |
| Dhaka | weekly exam against weekly refit | 25<!--fig:calendar.dhaka.exam_vs_refit.differing--> of 43<!--fig:calendar.dhaka.shipped.runs--> | −2.1% [−2.6, −0.9]<!--fig:calendar.dhaka.exam_vs_refit--> | 0.0% [−0.9, 0.0]<!--fig:calendar.dhaka.exam_vs_refit.all_weeks--> |
| Buenos Aires | weekly exam against weekly refit | 25<!--fig:calendar.buenos_aires.exam_vs_refit.differing--> of 35<!--fig:calendar.buenos_aires.shipped.runs--> | −1.0% [−1.7, −0.3]<!--fig:calendar.buenos_aires.exam_vs_refit--> | −0.3% [−1.2, 0.0]<!--fig:calendar.buenos_aires.exam_vs_refit.all_weeks--> |

A tie week is exactly no difference, so in some resampled years the typical week is a tie and the
interval stops at 0.0. The registered figure answers which arm forecast better in the weeks they
differed. This one answers how much that is worth over the whole year: at most
2.0%<!--fig:calendar.istanbul.refit_vs_shipped.all_weeks--> in any of the seven, and not
distinguishable from zero. The registration lists it as reported, not scored, so
the verdicts above stand.

**What this says about measuring a loop.** The comparison every earlier section uses, against
the first model never retrained, cannot tell a loop's decisions from the act of retraining. A
calendar is the baseline that can, and on its first run it found no gain that belongs to the
decisions.

The limits are the registration's. The gains are 2 to 5 points, every verdict comes from the nine,
and on the six alone no comparison clears zero in two cities. The weekly refit leaves out the most
recent week, as every challenger does. One cadence was tested. Whether to ship a calendar is an
open decision, and this section does not take it.

## Why a forecast was wrong

Run on 2026-11-23 with `python scripts/split_error.py --split`. The split, the controls and four
predictions were fixed in [the registration](registrations/2026-11-23-why-a-forecast-was-wrong.md),
committed as `f9306b3` before any week was split.

The loop retrains when its error grows, but an error can grow for reasons a retrain cannot
touch. So each week's error is split three ways, by asking how much smaller it would have been
with each of two things put right:

- **the weather forecast:** the same model given the weather as forecast on the day itself,
  rather than a week ahead;
- **the relation moving:** a model refitted on the four weeks around that week, so it has
  learned how weather turned into pollution at that time;
- **neither:** what is left with both put right, which no retrain on these inputs can reach.

The two are averaged over both orders, so the three parts add up to the week's whole error (the
Shapley split). Each part below is a share of the city's squared error over the year. The error
is summed over hours, so a smoggy week weighs more than a clean one. Each interval comes from
resampling the city's weeks in blocks.

Before any split was read:

- the models rebuilt by the new code matched the loop's own logged errors in every city;
- the weather part came out zero when both kinds of weather were the same;
- on the simulated city, turning up the relation's drift raised its share from
  0.5%<!--fig:split.positive.low--> to 88.4%<!--fig:split.positive.high-->.

All fifteen cities entered.

| | weather forecast | relation moving | neither | a real refit reaches | retrains on relation weeks |
|---|---|---|---|---|---|
| Delhi | −1% [−10, 8]<!--fig:split.delhi.weather--> | 57% [41, 69]<!--fig:split.delhi.relation--> | 44% [35, 58]<!--fig:split.delhi.unexplained--> | 11%<!--fig:split.delhi.reach--> | 7<!--fig:split.delhi.retrain_weeks_relation--> of 8<!--fig:split.delhi.retrain_weeks--> |
| Santiago | 4% [−1, 7]<!--fig:split.santiago.weather--> | 60% [46, 67]<!--fig:split.santiago.relation--> | 36% [27, 54]<!--fig:split.santiago.unexplained--> | 10%<!--fig:split.santiago.reach--> | 8<!--fig:split.santiago.retrain_weeks_relation--> of 13<!--fig:split.santiago.retrain_weeks--> |
| Kraków | 15% [9, 22]<!--fig:split.krakow.weather--> | 40% [21, 54]<!--fig:split.krakow.relation--> | 46% [35, 58]<!--fig:split.krakow.unexplained--> | 4%<!--fig:split.krakow.reach--> | 13<!--fig:split.krakow.retrain_weeks_relation--> of 21<!--fig:split.krakow.retrain_weeks--> |
| Johannesburg | 14% [12, 19]<!--fig:split.joburg.weather--> | 35% [9, 40]<!--fig:split.joburg.relation--> | 51% [47, 73]<!--fig:split.joburg.unexplained--> | 21%<!--fig:split.joburg.reach--> | 3<!--fig:split.joburg.retrain_weeks_relation--> of 12<!--fig:split.joburg.retrain_weeks--> |
| Melbourne | 11% [6, 17]<!--fig:split.melbourne.weather--> | 34% [2, 44]<!--fig:split.melbourne.relation--> | 54% [44, 86]<!--fig:split.melbourne.unexplained--> | 16%<!--fig:split.melbourne.reach--> | 2<!--fig:split.melbourne.retrain_weeks_relation--> of 9<!--fig:split.melbourne.retrain_weeks--> |
| Los Angeles | 12% [2, 21]<!--fig:split.la.weather--> | 38% [29, 50]<!--fig:split.la.relation--> | 49% [39, 61]<!--fig:split.la.unexplained--> | 31%<!--fig:split.la.reach--> | 4<!--fig:split.la.retrain_weeks_relation--> of 7<!--fig:split.la.retrain_weeks--> |
| Tokyo | 16% [10, 21]<!--fig:split.tokyo.weather--> | 16% [8, 27]<!--fig:split.tokyo.relation--> | 67% [58, 77]<!--fig:split.tokyo.unexplained--> | 10%<!--fig:split.tokyo.reach--> | 3<!--fig:split.tokyo.retrain_weeks_relation--> of 7<!--fig:split.tokyo.retrain_weeks--> |
| Shanghai | 13% [7, 18]<!--fig:split.shanghai.weather--> | 21% [14, 29]<!--fig:split.shanghai.relation--> | 66% [61, 74]<!--fig:split.shanghai.unexplained--> | −10%<!--fig:split.shanghai.reach--> | 1<!--fig:split.shanghai.retrain_weeks_relation--> of 8<!--fig:split.shanghai.retrain_weeks--> |
| São Paulo | 2% [−14, 8]<!--fig:split.sao_paulo.weather--> | 14% [7, 31]<!--fig:split.sao_paulo.relation--> | 84% [78, 89]<!--fig:split.sao_paulo.unexplained--> | −4%<!--fig:split.sao_paulo.reach--> | 0<!--fig:split.sao_paulo.retrain_weeks_relation--> of 10<!--fig:split.sao_paulo.retrain_weeks--> |
| Mexico City | 9% [1, 15]<!--fig:split.mexico_city.weather--> | 22% [13, 36]<!--fig:split.mexico_city.relation--> | 68% [60, 77]<!--fig:split.mexico_city.unexplained--> | 11%<!--fig:split.mexico_city.reach--> | 0<!--fig:split.mexico_city.retrain_weeks_relation--> of 2<!--fig:split.mexico_city.retrain_weeks--> |
| Cairo | −3% [−9, 6]<!--fig:split.cairo.weather--> | 34% [26, 41]<!--fig:split.cairo.relation--> | 69% [57, 79]<!--fig:split.cairo.unexplained--> | 11%<!--fig:split.cairo.reach--> | 7<!--fig:split.cairo.retrain_weeks_relation--> of 15<!--fig:split.cairo.retrain_weeks--> |
| Dhaka | 8% [3, 12]<!--fig:split.dhaka.weather--> | 38% [30, 45]<!--fig:split.dhaka.relation--> | 54% [47, 62]<!--fig:split.dhaka.unexplained--> | 18%<!--fig:split.dhaka.reach--> | 4<!--fig:split.dhaka.retrain_weeks_relation--> of 13<!--fig:split.dhaka.retrain_weeks--> |
| Karachi | 1% [−2, 5]<!--fig:split.karachi.weather--> | 28% [16, 34]<!--fig:split.karachi.relation--> | 71% [64, 83]<!--fig:split.karachi.unexplained--> | 7%<!--fig:split.karachi.reach--> | 2<!--fig:split.karachi.retrain_weeks_relation--> of 3<!--fig:split.karachi.retrain_weeks--> |
| Buenos Aires | 19% [13, 23]<!--fig:split.buenos_aires.weather--> | 18% [4, 30]<!--fig:split.buenos_aires.relation--> | 63% [53, 74]<!--fig:split.buenos_aires.unexplained--> | 26%<!--fig:split.buenos_aires.reach--> | 1<!--fig:split.buenos_aires.retrain_weeks_relation--> of 7<!--fig:split.buenos_aires.retrain_weeks--> |
| Istanbul | 19% [12, 26]<!--fig:split.istanbul.weather--> | 34% [24, 44]<!--fig:split.istanbul.relation--> | 48% [41, 53]<!--fig:split.istanbul.unexplained--> | 22%<!--fig:split.istanbul.reach--> | 5<!--fig:split.istanbul.retrain_weeks_relation--> of 15<!--fig:split.istanbul.retrain_weeks--> |

The first six are the cities every setting was chosen on, the other nine the held-out cities.
Each row adds up to 100% before rounding.

- **A real refit reaches:** the share of the relation part that the loop's own kind of refit,
  on the 180 days before the week, recovers. Where it is negative, the refit made the forecast
  worse.
- **Retrains on relation weeks:** of the weeks the loop retrained, how many had the relation as
  their largest part.

| # | predicted | what happened |
|---|---|---|
| P1 | what the model cannot see is the largest part | **held**: largest in 13<!--fig:split.p1.count--> cities, where 10<!--fig:split.two_thirds--> were needed |
| P2 | the relation, the part retraining can fix, is the smallest | **failed**: smallest in 1<!--fig:split.p2.count--> city |
| P3 | where the relation part is larger, retraining paid more | **held**: rank correlation 0.49<!--fig:split.p3.rho-->, one-sided p 0.032<!--fig:split.p3.p--> |
| P4 | most weeks the loop retrained were not relation weeks | **held**: 60<!--fig:split.p4.relation--> of 150<!--fig:split.p4.weeks--> were, 40% [32.5, 48.0]<!--fig:split.p4.share--> |

**Most of a week's error is beyond any retrain.** Neither fix explains a mean
58% [51, 65]<!--fig:split.mean.unexplained--> of the error, and that part is the largest in 13 of
the fifteen cities. The model sees six weather inputs and the hour of day. It never sees the
recent air or the emissions.

**The weather forecast is the smallest part, not the relation.** A same-day forecast removes a
mean 9% [5, 13]<!--fig:split.mean.weather--> of the error. A model that has caught up with the
relation removes 33% [25, 40]<!--fig:split.mean.relation-->. The weather part is the smallest of
the three in 14<!--fig:split.window_28.smallest.weather--> cities. This ranking barely depends on
the four-week window that separates the relation from the rest. At 14 and 56 days the mean
relation share is 32%<!--fig:split.window_14.mean.relation--> and
30%<!--fig:split.window_56.mean.relation-->, and the weather part stays the smallest in
13<!--fig:split.window_14.smallest.weather--> and 15<!--fig:split.window_56.smallest.weather-->
cities.

**A refit on the past reaches little of the relation part.** The relation part is measured with
a refit that has seen the week itself, so it is a ceiling. The loop's own kind of refit, on the
180 days before the week, recovers a median of 11%<!--fig:split.reach.median--> of it, ranging
from −10%<!--fig:split.reach.min--> to 31%<!--fig:split.reach.max--> across cities. Most of what
a week needed was not in the months before it. That fits the calendar test, where a refit every
week beat the loop in three cities and by at most
2.0%<!--fig:calendar.istanbul.refit_vs_shipped.all_weeks--> over the whole year. This run cannot
say whether a shorter window, or a model with more inputs, would reach more.

**The relation part ranks the cities as retraining's gain does.** Delhi and Santiago, the two
largest gains among the six, have the two largest relation shares,
57%<!--fig:split.delhi.relation--> and 60%<!--fig:split.santiago.relation-->. The six and the nine
each rank the same way on their own: 0.66<!--fig:split.p3.six.rho--> and
0.62<!--fig:split.p3.nine.rho-->. Those groups are too small to test, but the correlation is not
carried by the cities the loop was tuned on.

**Most retrains were not relation weeks, but relation weeks drew more of them.**
40%<!--fig:split.p4.share--> of the weeks the loop retrained had the relation as their largest
part. Of the weeks it did not retrain, 22%<!--fig:split.other_weeks.share--> did
(87<!--fig:split.other_weeks.relation--> of 393<!--fig:split.other_weeks-->). So a week the loop
retrained was almost twice as likely as any other week to be a relation week. Even so, most of its
retrains landed on weeks where neither fix was the main cause. P4 held
by its count with little to spare: resampling whole cities puts the share at
40% [28, 51]<!--fig:split.p4.by_city-->.

**What this says about measuring a loop.** An alarm that watches the error alone cannot tell
why the error rose. The split can, after the fact, and on its first run it ranked cities the way
retraining's gains do. It also separates what moved from what a retrain can recover. The
relation is about a third of the error, and a refit on past data recovers about a tenth of that.
On this evidence, the loop's retraining is limited less by when it fires than by what a refit on
past data can learn.

Under the registration's outcome table:

- the split may now be published week by week as the loop's reason for a miss (P3);
- the alarms are worth another look, scored against the weekly refit (P2);
- a "do not trust this forecast" path is worth building in plan item 4 (P4).

None of these changes the loop. That is an open decision, and this section does not take it.

The limits are the registration's:

- **The target is CAMS model output,** made from CAMS's own analysed weather.
- **Same-day weather is still a forecast,** hours ahead, so the weather part is a lower bound.
- **The relation part is a ceiling** on what retraining could fix.
- **One model class was used.**
- **Each city holds about 2 to 10 independent observations.**

Two more limits:

- **Delhi's split depends on the order.** Its interaction is −18.1%<!--fig:split.delhi.interaction-->,
  large enough that its weather part changes sign depending on which fix is taken first.
- **The cross-city means were computed after the results.** They and their t intervals come from
  `split_error.py --describe`, added after the run, and are descriptions: at fifteen cities the
  registration's simulation found such intervals too narrow.

## The alarms on a simulated city

A real city's drift has no known cause. The simulated city has two dials, one for the weather and one for
how weather becomes pollution. [`sweep_knobs.py`](../scripts/sweep_knobs.py) fits a model on April to June
as the loop fits its own, then reads the alarms on one 14-day window in October, in
20<!--fig:control.years--> simulated years. There is no weekly replay and nothing is retrained. Re-run on
2026-12-27 with the loop's current settings.

| dial turned 0 → 2 | weather index (PSI) | error ratio | years the error alarm fires |
|---|---|---|---|
| **the weather** | 1.81× [1.61, 2.38]<!--fig:control.weather.psi--> | 1.01× [1.00, 1.05]<!--fig:control.weather.perf--> | 0<!--fig:control.weather.ratio_years--> |
| **the relation** | 1.00× [1.00, 1.00]<!--fig:control.relation.psi--> | 5.85× [5.57, 6.48]<!--fig:control.relation.perf--> | 20<!--fig:control.relation.ratio_years--> |

Brackets are the lowest and highest year, not an interval.

- **The error alarm answers to its own cause.** With only the weather changed it never fires. From a
  relation dial of 0.5 it fires in all 20<!--fig:control.relation.half.ratio_years--> years.
- **The weather alarm cannot tell a change from a season.** With both dials at zero its index is
  6.8<!--fig:control.zero.psi-->, against an alarm level of 0.25, and it fires in all
  20<!--fig:control.zero.psi_years--> years.
- **The second retrain alarm is not tested by this.** It fires in 0<!--fig:control.relation.skill_years-->
  years even with the relation dial at 2.
- **One thing flatters the error alarm.** Pollution here is a linear function of the weather, as the model
  assumes, so unfamiliar weather costs it nothing. In a real city it can.

## The analysis of the first loop

The full analysis of the loop as it ran until 2026-11-10 is in
[evaluation-first-loop.md](evaluation-first-loop.md): each city in detail, the baselines,
why the retrain alarm goes deaf, how well the promotion exam predicts, the five fixes as
first measured, and the first model ablation. It is kept, with every figure still checked
against that loop's outputs, because it is the reasoning that led to the change. Where it
and this page differ, this page describes the loop as it ships.

## The loop as it ships now, against the loop as it first shipped

Run 2026-09-22 with `python scripts/rebaseline.py`, and it is the next step the
section above keeps asking for, taken through the loop rather than beside it. It
was written to sit next to the published figures and replace none of them, which
is the habit [HISTORY.md](HISTORY.md) exists to keep. On 2026-11-10 its `fixed`
arm became the configuration every profile ships, and the text below is left as
it was written before that decision: "shipped" in it means the loop as first
shipped.

Two arms per city, identical but for the two decisions this project has measured
and not taken: the Ridge penalty chosen at every fit by forward-chaining CV over
the window being fitted (D5), and the model-independent skill floor at −0.5 (D1).

**The shipped arm reproduces all six published premiums to the decimal**, so the
harness is measuring what this page measured.

| | premium, first shipped | premium, as it ships now | median served RMSE | fires | longest silence |
|---|---|---|---|---|---|
| **Delhi** | +49.4% [+33.7, +61.8]<!--fig:rebaseline.delhi.shipped--> | **+22.8% [+11.8, +36.4]**<!--fig:rebaseline.delhi.fixed--> | 40.44<!--fig:rebaseline.delhi.shipped.rmse--> → 40.11<!--fig:rebaseline.delhi.fixed.rmse--> | 9<!--fig:rebaseline.delhi.shipped.fires--> → 8<!--fig:rebaseline.delhi.fixed.fires--> of 39 | 21w<!--fig:rebaseline.delhi.shipped.silence--> → 21w<!--fig:rebaseline.delhi.fixed.silence--> |
| **Santiago** | +17.3% [+9.0, +37.0]<!--fig:rebaseline.santiago.shipped--> | +17.5% [+8.6, +37.1]<!--fig:rebaseline.santiago.fixed--> | 24.54<!--fig:rebaseline.santiago.shipped.rmse--> → 24.55<!--fig:rebaseline.santiago.fixed.rmse--> | 13<!--fig:rebaseline.santiago.shipped.fires--> → 13<!--fig:rebaseline.santiago.fixed.fires--> of 21 | 3w<!--fig:rebaseline.santiago.shipped.silence--> → 3w<!--fig:rebaseline.santiago.fixed.silence--> |
| **Johannesburg** | +14.9% [+8.7, +21.4]<!--fig:rebaseline.joburg.shipped--> | **+9.7% [+4.6, +14.0]**<!--fig:rebaseline.joburg.fixed--> | 21.13<!--fig:rebaseline.joburg.shipped.rmse--> → 21.72<!--fig:rebaseline.joburg.fixed.rmse--> | 11<!--fig:rebaseline.joburg.shipped.fires--> → 12<!--fig:rebaseline.joburg.fixed.fires--> of 19 | 3w<!--fig:rebaseline.joburg.shipped.silence--> → 3w<!--fig:rebaseline.joburg.fixed.silence--> |
| **Kraków** | +6.5% [−15.3, +27.5]<!--fig:rebaseline.krakow.shipped--> | +5.7% [−14.8, +26.8]<!--fig:rebaseline.krakow.fixed--> | 17.49<!--fig:rebaseline.krakow.shipped.rmse--> → 17.49<!--fig:rebaseline.krakow.fixed.rmse--> | 14<!--fig:rebaseline.krakow.shipped.fires--> → 21<!--fig:rebaseline.krakow.fixed.fires--> of 48 | **30w<!--fig:rebaseline.krakow.shipped.silence--> → 22w<!--fig:rebaseline.krakow.fixed.silence-->** |
| **Melbourne** | +1.2% [−0.6, +3.0]<!--fig:rebaseline.melbourne.shipped--> | **+5.6% [+2.0, +6.6]**<!--fig:rebaseline.melbourne.fixed--> | 3.97<!--fig:rebaseline.melbourne.shipped.rmse--> → 4.01<!--fig:rebaseline.melbourne.fixed.rmse--> | 8<!--fig:rebaseline.melbourne.shipped.fires--> → 9<!--fig:rebaseline.melbourne.fixed.fires--> of 30 | 15w<!--fig:rebaseline.melbourne.shipped.silence--> → 15w<!--fig:rebaseline.melbourne.fixed.silence--> |
| **Los Angeles** | −13.4% [−36.9, −3.8]<!--fig:rebaseline.la.shipped--> | **−3.5% [−25.6, +3.0]**<!--fig:rebaseline.la.fixed--> | 10.91<!--fig:rebaseline.la.shipped.rmse--> → 10.21<!--fig:rebaseline.la.fixed.rmse--> | **1<!--fig:rebaseline.la.shipped.fires--> → 7<!--fig:rebaseline.la.fixed.fires--> of 36** | **35w<!--fig:rebaseline.la.shipped.silence--> → 16w<!--fig:rebaseline.la.fixed.silence-->** |

Bold where an interval moved across zero, or where the loop's behaviour changed.

**The premium falls where the model was doing the work.** Delhi's more than
halves and stays clear of zero, which is the ablation's finding arriving through
the loop: a champion that is no longer under-regularised leaves less for a
retrain to recover. Johannesburg's falls by a third the same way.

**Los Angeles stops being a harm.** −3.5% [−25.6, +3.0]<!--fig:rebaseline.la.fixed--> covers zero. The cost
half of the headline does not survive here either, which is three separate
measurements now saying so.

**The loop acts where it had stopped acting.** Los Angeles fires 7 times in 36
weeks instead of once, and its longest silence falls from 35 weeks to 16;
Kraków's from 30 to 22. That is the skill floor doing what its own sweep said,
and it is the difference between a loop that adjusts and one that has gone deaf.

**Melbourne went the other way, and the prediction written before the run said it
would not.** It moves from +1.2% [−0.6, +3.0]<!--fig:rebaseline.melbourne.shipped--> to +5.6% [+2.0, +6.6]<!--fig:rebaseline.melbourne.fixed-->: a null
result becoming a positive one. Read it as a caution rather than a win. The
premium compares an arm against *its own* frozen champion, so a tuned control
that generalises worse would raise the premium without the loop improving at all,
and Melbourne's median served error does get slightly worse (3.97 → 4.01).
Johannesburg's worsens too (21.13 → 21.72). Tuning per fit is not free, and a
premium is not an accuracy.

Scored against the predictions written before the first replay: Delhi falls
(yes), Los Angeles covers zero (yes), Kraków and Melbourne stay null (**no** —
Melbourne moved), the quiet cities fire more and go silent for less (yes, in Los
Angeles and Kraków), median error improves in most cities (**no** — two improve,
two are flat, two are slightly worse).

### Can the ratcheting trigger just be deleted?

The `fixed` arm leaves the ratio trigger in place and adds a second trigger
beside it, which compensates for the fault rather than removing it. The cheaper
fix would be to delete the ratchet: one trigger, model-independent, nothing to
reset upward. A third arm asks that directly — tuning and the floor as before,
`perf_drift_threshold` set to infinity so the ratio can never fire. Added after
the first run, so it is exploratory rather than predicted.

**It does not work, and it is not close.** Without the ratio trigger the loop
mostly stops acting:

| | fires, both triggers | fires, floor only | longest silence | median served RMSE |
|---|---|---|---|---|
| Johannesburg | 12 of 19 | **0 of 19** | 3w → 19w | 21.72 → 21.72 |
| Melbourne | 9 of 30 | **0 of 30** | 15w → 30w | 4.01 → 4.04 |
| Santiago | 13 of 21 | 2 of 21 | 3w → 11w | 24.55 → 24.55 |
| Delhi | 8 of 39 | 3 of 39 | 21w → 21w | 40.11 → **44.67** |
| Los Angeles | 7 of 36 | 2 of 36 | 16w → 34w | 10.21 → 9.91 |
| Kraków | 21 of 48 | 11 of 48 | 22w → 15w | 17.49 → 18.25 |

Two cities never retrain at all, and Delhi — where retraining genuinely pays —
loses five of its eight retrains and 4.6 µg/m³ of accuracy. The floor asks
whether the champion is 50% worse than a daily profile, which is a backstop for a
model that has become bad in absolute terms, not a detector of the ordinary
decay the ratio catches. The two triggers answer different questions, and the
ratchet is the price of the cheap one.

So the loop keeps both, and the ratchet stays a known fault with a backstop
rather than a fault that was removed. Read the floor-only premiums with care:
with two acted windows or none, the bootstrap returns intervals like
[−102.3, +28.6]<!--fig:rebaseline.krakow.floor_only--> and, in Los Angeles, [−inf, +inf]. That is the resampling saying
it has nothing to work with, and it is the reason those rows are read as
behaviour rather than as premiums.

**What this does not settle.** D1 and D5 are decisions, and this is evidence for
them rather than a substitute for taking them. Both were taken on 2026-11-10. One replay per city, six cities
chosen for contrast, no multiple-comparisons correction, and the two arms do not
share a control. The tuning grid had to be widened before any of it could be
believed: a 180-day challenger window optimises at alpha 3000, past
`ALPHA_GRID`'s top of 1000, so the loop tunes over `LOOP_ALPHA_GRID` instead and
the published grid is left exactly as it was.

## Limitations

### Of the evidence

- **Two of the six cities show nothing measurable.** Kraków reads
  +5.8% [−75.9, +26.6]<!--fig:krakow.served--> and Los Angeles −6.7% [−36.3, +3.2]<!--fig:la.served-->.
- **Six cities, chosen for contrast and not sampled.** Only the second alarm has been tested
  outside them. The premiums, the exam's calibration and the other four fixes have not.
- **What it calls drift is mostly the season.** When the first season returned a year later, a weekly
  refit was no longer ahead of last year's model in 9<!--fig:season.season--> of
  11<!--fig:season.cities--> cities
  ([the correction](proposals/2026-12-27-correction.md#2-the-test-bed-changes-season-more-than-it-drifts)).
- **The registered tests count a new model's exam week as service.** Scored on the weeks really
  served, the premium is smaller in 12<!--fig:correction.count.smaller--> of fifteen cities.
- **The registered tests' 95% intervals are too narrow.** On made-up data with no effect they cleared
  zero 14.6%<!--fig:correction.interval.published.median_pct--> of the time in the median city. At 99%
  on served weeks, 5<!--fig:correction.interval.level_99.pays--> of the fifteen cities pay where 7 did:
  Dhaka and Karachi no longer clear zero.
- **The design is small.** A city's replay holds about 2 to 10 independent observations, and
  no interval is corrected for the others read beside it. "Nothing measurable" means not
  detectable at this size.
- **The exam's long-serving group is 2<!--fig:gate.long.n--> promotions.** That gives a direction
  and no size, and the twenty-week split was chosen after seeing where the evidence turned.
- **Each premium is measured against its own configuration's first model.** A first model
  that generalises worse raises the premium without the loop serving better forecasts, which
  is why Melbourne's rise is read with care.
- **The model-class check rests on two cities**, and in Los Angeles the tree is the better
  model by only 0.07 µg/m³.
- **The pooled baseline is fitted at the default penalty** while each city's own model is
  tuned at every fit, which tilts "one model or six" a little against the pooled model.
- **The retrain-alarm and exam analyses in
  [evaluation-first-loop.md](evaluation-first-loop.md) were not redone** on the loop as it
  ships. The sweeps and the ablation were.
- **The target is a model's estimate, not a measurement.** PM2.5 here is CAMS output, so a
  change in how CAMS is produced would read as drift.

### Of the loop

- **Its decisions are not shown to beat a calendar.** A model trained every week and shipped
  without an exam was better than the loop in 3<!--fig:calendar.refit_vs_shipped.better--> of
  fifteen cities and worse in none, over the weeks the two forecasts differed
  ([above](#the-loop-against-retraining-on-a-calendar)). Counted over every week, the gain is at
  most 2.0%<!--fig:calendar.istanbul.refit_vs_shipped.all_weeks--> in any city and clears zero
  in none. The alarms and the exam save compute, 100<!--fig:correction.seconds.saved-->
  processor-seconds over all fifteen cities, and are not shown to add accuracy.
- **A plain daily profile beats it.** The mean of the last 30 days for that hour had a lower error in
  13<!--fig:correction.count.lower_rmse.profile--> of fifteen cities.
- **Most of its error is beyond any retrain.** A mean
  58% [51, 65]<!--fig:split.mean.unexplained--> of a week's error is explained neither by a
  better weather forecast nor by a refit through the week. Of the part a refit could fix, the
  loop's kind of refit recovers a median of 11%<!--fig:split.reach.median-->
  ([above](#why-a-forecast-was-wrong)).
- **The first retrain alarm still ratchets.** The second is a backstop and not a repair: the
  longest silences fall from 30<!--fig:rebaseline.krakow.shipped.silence--> weeks to
  22<!--fig:rebaseline.krakow.fixed.silence--> in Kraków and from 35<!--fig:rebaseline.la.shipped.silence--> to
  16<!--fig:rebaseline.la.fixed.silence--> in Los Angeles, and deleting the first alarm was tried and is worse.
- **The second alarm is kept for the silences it shortens, not for accuracy.** On nine cities
  outside the six its effect on accuracy had no consistent sign, and the city with the most
  changed weeks, Dhaka, leans negative at −6.0% [−19.0, +9.2]<!--fig:heldout.dhaka.acted-->.
- **The model is weak.** R² on the most-drifted window is near zero or negative in several
  cities. An hour's PM2.5 from a week-old weather forecast is hard, and the loop is the
  subject here, not the model.
- **Inputs it lacks.** Boundary layer height, which sets the volume pollution is diluted
  into, is not archived at a seven-day lead. There are no lagged PM2.5 terms, by choice: they
  would help in the quiet cities and would also absorb the drift the loop exists to catch.
- **Settings argued and not swept.** The 180-day training window, and the single seven-day
  lead.
- **It is a zero-infrastructure demo.** State lives in git, artifact paths are absolute, and
  serving is one container per city with `POST /reload` called by hand. A production loop
  would use a hosted tracking server and have the loop call the reload.
