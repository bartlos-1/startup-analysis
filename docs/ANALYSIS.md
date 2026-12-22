# Exit analysis, version 2

The first version (`startup_analysis.ipynb`) compared the share of companies that had ever exited. This version asks two questions that take time into account:

1. How likely is a funded startup to be acquired or go public within five years of its first funding, and how does that vary by sector?
2. Two years after first funding, what can you already tell about who will exit?

## 1. The cohort

The cohort is 30,379 companies first funded between 2005 and 2013. Each is followed from its first funding date to its first outcome, or to the end of the data on 12 December 2013.

| Step | Companies |
|---|---|
| Any recorded funding | 31,707 |
| First funding undated or outside 2005–2013 | −863 |
| Exit or closure with no date | −198 |
| Exit or closure dated before first funding | −267 |
| **Cohort** | **30,379** |

A recorded amount of $0 means undisclosed, so it is treated as missing.

What changed from version 1:

- It covered all 196,553 companies, but only 16% have recorded funding, and 71% of the exits were companies without any.
- It gave a company funded in 2013 the same weight as one funded in 2005, although the newer one had had almost no time to exit.

## 2. Time to exit

![Cumulative incidence](../reports/cumulative_incidence.png)

Five years after first funding, 13.1% of companies had exited (95% CI 12.6–13.7%), almost all through acquisition, and 10.6% were recorded as closed. Acquisition, IPO and closure are competing outcomes, so these are Aalen-Johansen estimates. A Kaplan-Meier curve that treated closures as censored would overstate exits.

![Sectors](../reports/sectors.png)

- **Biotech falls from 2nd to 12th** of the 22 sectors with at least 300 funded companies. Semiconductors fall from 1st to 5th.
- **Web (16.0%) is ahead of biotech (10.7%).** Version 1 claimed that technical sectors beat consumer and web sectors. That does not hold in general. Security and enterprise still rank high.
- **Sectors differ less than they seemed to.** The spread between them (standard deviation of log-odds) is 34% smaller than in version 1.

Many neighbouring sectors have overlapping intervals, so the exact order should not be over-read. A Cox model that compares only companies first funded in the same year agrees on the main contrast: relative to software, the exit hazard ratio is 1.44 for web (1.25–1.66) and 0.73 for biotech (0.62–0.87). All sectors are in [`reports/sectors.csv`](../reports/sectors.csv).

## 3. Predicting exits from year two

The model sees a company as it stood exactly two years after first funding: rounds raised, disclosed amount, number of investors, type of funding, time since the last round, sector and whether it is in the US. Companies that had already exited or closed are left out.

Each test has one prediction date. Training outcomes are cut off at that date, and every test company reaches its two-year mark on or after it. The model is a pair of logistic regressions on company-months, one for exit and one for closure, combined into a probability of exit within the horizon.

![Model results](../reports/model.png)

| | 3-year horizon | 5-year horizon |
|---|---|---|
| Prediction date | 1 Jan 2010 | 1 Jan 2008 |
| Training companies (exits seen) | 5,606 (385) | 1,883 (65) |
| Test companies (exits) | 2,131 (174) | 1,691 (321) |
| AUC, sector only | 0.52 | 0.47 |
| AUC, rounds only | 0.60 | 0.58 |
| **AUC, full model (95% CI)** | **0.68 (0.63–0.72)** | **0.56 (0.53–0.60)** |
| Mean predicted / actual exit rate | 9.5% / 8.2% | 16.0% / 19.0% |

- **Three years: a modest but real signal.** The full model beats counting rounds by 0.03 to 0.12 AUC (95% CI). The top tenth of companies by score exited at 15%, against 8% overall.
- **Five years: no gain over counting rounds.** With only 65 exits to learn from by January 2008, the full model is no better than the single feature, and its probabilities are poorly calibrated.
- **Sector alone predicts almost nothing.**
- **Rounds raised by year two do carry information.** In the 3-year test, 6% of companies with one round exited, against 14% with two.

The 5-year horizon was the original plan. The 3-year result is the more trustworthy one because it has more training exits and because 89% of its test companies were already in the database at their two-year mark, against 18% for the 5-year test. Both are reported, and neither model was tuned on its test set.

## Limitations

- **Hindsight in the database.** Crunchbase records begin in 2007, so earlier companies were added later, and successful ones were probably more likely to be added. On companies recorded live, the 3-year AUC is unchanged at 0.68.
- **Missing closures.** Very few closures are recorded before 2008, and "operating" is the default status. True closure rates are probably higher.
- **Exits are not all successes.** An acquisition may be a small sale at a loss, and 73% of acquisitions have no recorded price.
- **Category and country are as of 2013,** not as of the two-year mark.
- **The data ends in 2013.** These are historical associations, not causes or current investment advice.

## Reproduce it

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest
.venv/bin/python -m exits.run        # downloads the data (120 MB) on first use
```
