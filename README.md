# Startup exit analysis

How likely is a funded startup to be acquired or go public, and how early can you tell? This project follows 30,379 companies from their first funding round, using survival analysis with competing risks and a prediction model tested on a later cohort. The data is a Crunchbase snapshot that ends in December 2013.

**Main result:** much of the sector ranking in my first version came from how I had built the sample. With the sample fixed, biotech drops from 2nd to 12th of 22 sectors, and the gaps between sectors shrink by a third.

![Exit rate by sector, before and after fixing the cohort](reports/sectors.png)

## Findings

- **About 13% of funded startups exit within five years** of first funding, nearly all by acquisition. Another 11% are recorded as closed.
- **Technical sectors do not beat web companies across the board.** Security and enterprise rank high, but web (16%) is ahead of biotech (11%).
- **Exits over the next three years are somewhat predictable at year two.** Using only what was known two years after first funding, the model reaches an AUC of 0.68 (95% CI 0.63–0.72). Counting funding rounds gives 0.60, and sector alone gives 0.52.
- **Exits over the next five years are not, with this data.** The model scores 0.56, no better than counting rounds (0.58). Only 65 training exits had happened by the prediction date.

The full method, results and limitations are in [`docs/ANALYSIS.md`](docs/ANALYSIS.md).

## What I got wrong in v1

The first version is the notebook [`startup_analysis.ipynb`](startup_analysis.ipynb), kept as it was.

| v1 | Why it was a problem | Now |
|---|---|---|
| Called the companies "venture-backed" but used all 196,553 | Only 16% have any recorded funding, and 71% of the exits were companies without any | Funded companies only |
| Compared the share that had ever exited | A company funded in 2013 had almost no time to exit | Time to exit from first funding, with companies still operating treated as censored |
| Linked exits to total lifetime funding rounds | Uses rounds raised after the point where you would be predicting | Only what was known two years after first funding |
| Counted undisclosed funding as $0 | Pulled down the funding medians | Treated as missing |
| Dropped the date columns as too incomplete | First funding date is 99% complete for funded companies | Dates drive the whole analysis |

## How the model is tested

Each test has a single prediction date. Training outcomes are cut off at that date, and the companies in the test set reach their two-year mark on or after it. The [tests](tests/test_exits.py) check that later funding rounds cannot change a company's features and that training never sees an outcome from after the prediction date.

## Run it

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest
.venv/bin/python -m exits.run        # downloads the data (120 MB) on first use
```

## Layout

```
exits/
  data.py        download, cleaning and the funded-company cohort
  survival.py    cumulative incidence with competing risks, Cox model by sector
  model.py       two-year features, time-based split, exit model and baselines
  figures.py     charts
  run.py         runs every step and writes to reports/
tests/           cohort, survival and date-leakage tests
reports/         results (CSV, JSON) and charts
docs/ANALYSIS.md method, results and limitations
```

## Limitations

These are historical associations, not causes or current investment advice. Closures are under-recorded, especially before 2008. Companies from before Crunchbase existed were added in hindsight, which probably favours successful ones. An acquisition is counted as an exit even if it was a small sale at a loss.

## Data and tools

[Startup Investments](https://www.kaggle.com/datasets/justinas/startup-investments) on Kaggle. Python, pandas, scikit-learn, lifelines, Matplotlib, pytest.
