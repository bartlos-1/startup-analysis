"""Predict exit within a horizon using only what was known two years after first funding.

Each split has one prediction date D. Training companies reached their two-year
landmark before D and their outcomes are censored at D. Test companies reach the
landmark on or after D. So nothing that happened after D informs the fit.
"""
import numpy as np
import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .data import DAYS_PER_MONTH, SNAPSHOT

LANDMARK_YEARS = 2
FEATURES = {
    "base rate": [],
    "sector only": ["sector"],
    "rounds only": ["rounds"],
    "full": ["sector", "usa", "rounds", "log_raised", "undisclosed", "investors",
             "had_series_round", "months_since_round"],
}


def landmark_table(cohort, rounds, investments):
    """Companies still independent and open at the landmark, with features as of that day."""
    d = cohort.copy()
    d["landmark"] = d.first_funding_at + pd.DateOffset(years=LANDMARK_YEARS)
    d = d[(d.landmark <= SNAPSHOT) & ~(d.event_at <= d.landmark)].set_index("id")

    r = rounds.merge(d[["landmark"]], left_on="object_id", right_index=True)
    r = r[r.funded_at <= r.landmark]
    g = r.groupby("object_id")
    d["rounds"] = g.size()
    d["log_raised"] = np.log1p(g.raised_amount_usd.sum())  # disclosed amounts only
    d["undisclosed"] = g.raised_amount_usd.apply(lambda s: s.isna().any()).astype(float)
    d["had_series_round"] = r.funding_round_type.isin(
        ["venture", "series-a", "series-b", "series-c+"]).groupby(r.object_id).any().astype(float)
    d["months_since_round"] = (d.landmark - g.funded_at.max()).dt.days / DAYS_PER_MONTH
    i = investments.merge(r[["funding_round_id", "object_id"]], on="funding_round_id")
    d["investors"] = i.groupby("object_id").investor_object_id.nunique()
    d["investors"] = np.log1p(d.investors.fillna(0))
    d["usa"] = (d.country_code == "USA").astype(float)
    return d.dropna(subset=["rounds"])  # drops the few whose round dates are missing


def person_months(d, cutoff):
    """One row per company-month at risk after the landmark, observed up to `cutoff`."""
    seen = d.event_at.notna() & (d.event_at < cutoff)
    end = d.event_at.where(seen, cutoff)
    n = np.floor((end - d.landmark).dt.days / DAYS_PER_MONTH).astype(int) + seen
    rows = d.loc[d.index.repeat(n)]
    k = rows.groupby(level=0, sort=False).cumcount().to_numpy()
    last = k == np.repeat(n.to_numpy(), n) - 1
    ended = last & np.repeat(seen.to_numpy(), n)
    kind = rows.event.to_numpy()
    return rows.assign(k=k, exit=ended & np.isin(kind, ["acquisition", "ipo"]),
                       closed=ended & (kind == "closed"))


def _hazard_model(features):
    cat = [f for f in features if f == "sector"]
    num = [f for f in features if f != "sector"] + ["k"]
    ct = make_column_transformer(
        (OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=200), cat),
        (StandardScaler(), num))
    return make_pipeline(ct, LogisticRegression(max_iter=1000))


def fit_predict(train_pm, test, features, horizon):
    """P(exit within `horizon` months), treating closure as a competing event."""
    grid = test.loc[test.index.repeat(horizon)].assign(k=np.tile(np.arange(horizon), len(test)))
    h = {}
    for cause in ["exit", "closed"]:
        model = _hazard_model(features).fit(train_pm, train_pm[cause])
        h[cause] = model.predict_proba(grid)[:, 1].reshape(len(test), horizon)
    alive = np.cumprod(1 - h["exit"] - h["closed"], axis=1)
    alive = np.hstack([np.ones((len(test), 1)), alive[:, :-1]])
    return (h["exit"] * alive).sum(axis=1)


def split(table, test_year, horizon_years):
    """Train/test split around the prediction date implied by the test cohort."""
    cutoff = pd.Timestamp(f"{test_year + LANDMARK_YEARS}-01-01")
    train = table[table.landmark < cutoff]
    deadline = table.landmark + pd.DateOffset(years=horizon_years)
    test = table[(table.cohort == test_year) & (deadline <= SNAPSHOT)].copy()
    test["y"] = (test.event.isin(["acquisition", "ipo"])
                 & (test.event_at <= deadline.loc[test.index])).astype(int)
    return train, test, cutoff


def evaluate(table, test_year, horizon_years, n_boot=500, seed=0):
    train, test, cutoff = split(table, test_year, horizon_years)
    pm = person_months(train, cutoff)
    y = test.y.to_numpy()
    preds = {name: fit_predict(pm, test, f, horizon_years * 12) for name, f in FEATURES.items()}

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(y), (n_boot, len(y)))
    auc_boot = {n: np.array([roc_auc_score(y[i], p[i]) for i in idx]) for n, p in preds.items()}
    # was the company already in the database at its landmark, or added in hindsight?
    live = (test.created_at <= test.landmark).to_numpy()

    out = {"prediction_date": str(cutoff.date()), "horizon_years": horizon_years,
           "n_train": len(train), "train_exits": int(pm.exit.sum()),
           "n_test": len(test), "test_exits": int(y.sum()), "test_exit_rate": y.mean(),
           "n_test_recorded_live": int(live.sum()), "models": {}}
    for name, p in preds.items():
        top = np.argsort(-p, kind="stable")[: len(p) // 10]
        gain = auc_boot["full"] - auc_boot[name]
        out["models"][name] = {
            "auc": roc_auc_score(y, p), "auc_ci": np.percentile(auc_boot[name], [2.5, 97.5]).tolist(),
            "full_minus_this_auc_ci": np.percentile(gain, [2.5, 97.5]).tolist(),
            "average_precision": average_precision_score(y, p),
            "brier": brier_score_loss(y, p), "mean_predicted": p.mean(),
            "top_decile_exit_rate": y[top].mean() if name != "base rate" else None,
            "auc_recorded_live": roc_auc_score(y[live], p[live]),
        }
    test = test.assign(p=preds["full"])
    return out, test
