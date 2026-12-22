# Startup exit analysis

How likely is a funded startup to be acquired or go public, and how early can you tell? I followed 30,379 companies from their first funding round to find out. The data is a Crunchbase snapshot that stops in December 2013.

This is my second attempt. The first ranked sectors by exit rate, and much of that ranking turned out to come from how I had picked the companies. With that fixed, biotech drops from 2nd to 12th of 22 sectors and the gaps between sectors shrink by a third.

![Exit rate by sector, before and after fixing the cohort](reports/sectors.png)

## What I found

About 13% of funded startups exit within five years of their first funding. Nearly all of those are acquisitions, and fewer than 1% of companies go public. Another 11% are recorded as closed.

My first version said technical sectors beat web companies. They don't, at least not as a group. Security and enterprise do rank high, but 16% of web companies exit within five years against 11% in biotech.

I also tried predicting exits, using only what was known two years after a company's first funding. Looking three years ahead, the model gets an AUC of 0.68 (95% CI 0.63–0.72). Just counting funding rounds gets 0.60, and knowing only the sector gets 0.52, barely better than a coin flip.

Five years ahead, it doesn't work. The model scores 0.56 and counting rounds scores 0.58. Only 65 of the training companies had exited by the prediction date, which isn't much to learn from.

[`docs/ANALYSIS.md`](docs/ANALYSIS.md) has the full method and results.

## What I got wrong in v1

The original notebook is still here: [`startup_analysis.ipynb`](startup_analysis.ipynb).

| What I did | Why it was wrong | What I do now |
|---|---|---|
| Called the companies "venture-backed" but used all 196,553 | Only 16% have any recorded funding, and 71% of the exits were companies with none | Keep funded companies only |
| Compared the share that had ever exited | A company funded in 2013 had almost no time to exit | Measure time from first funding, and treat companies still operating as censored |
| Linked exits to total funding rounds | That includes rounds raised after the point where you'd be predicting | Count only rounds raised in the first two years |
| Counted undisclosed funding as $0 | It dragged the medians down | Treat it as missing |
| Dropped the dates as too incomplete | First funding date is 99% complete for funded companies | Build the whole analysis on dates |

## Keeping the future out of the model

Each test has one prediction date. Nothing that happened after it reaches the training data, and every test company hits its two-year mark on or after it. This is easy to break by accident, so the [tests](tests/test_exits.py) check it: adding a later funding round must not change a company's features, and training must not see a later exit.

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

The data is old, and these are associations, not causes. Closures are under-recorded, especially before 2008. Companies older than Crunchbase itself were added in hindsight, which probably favours the ones that did well. And an acquisition counts as an exit even if it was a small sale at a loss, because most deals have no recorded price.

## Data and tools

The data is [Startup Investments](https://www.kaggle.com/datasets/justinas/startup-investments) on Kaggle. I used Python with pandas, scikit-learn, lifelines, Matplotlib and pytest.
