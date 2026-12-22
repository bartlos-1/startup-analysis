"""Cumulative incidence with competing risks (Aalen-Johansen, monthly steps)."""
import numpy as np
import pandas as pd
from lifelines import CoxPHFitter

EVENTS = ["acquisition", "ipo", "closed"]


def _counts(months, event, horizon):
    m = np.minimum(np.floor(np.asarray(months)).astype(int), horizon)
    codes = np.asarray(pd.Categorical(event, categories=["none"] + EVENTS).codes)
    return m, codes


def _cif_from_table(table):
    """table[month, code] -> CIF[month, event]. Last row holds everyone beyond the horizon."""
    at_risk = table.sum(axis=1)[::-1].cumsum()[::-1]
    hazard = table[:-1, 1:] / np.maximum(at_risk[:-1, None], 1)
    surv_after = np.cumprod(1 - hazard.sum(axis=1))
    surv_before = np.concatenate([[1.0], surv_after[:-1]])
    return np.cumsum(hazard * surv_before[:, None], axis=0)


def cumulative_incidence(months, event, horizon):
    """P(event by month t), t = 1..horizon, one column per competing event."""
    m, codes = _counts(months, event, horizon)
    table = np.zeros((horizon + 1, 4))
    np.add.at(table, (m, codes), 1)
    return pd.DataFrame(_cif_from_table(table), columns=EVENTS,
                        index=pd.RangeIndex(1, horizon + 1, name="month"))


def exit_probability(months, event, horizon, n_boot=500, seed=0):
    """P(acquired or IPO by horizon) with a 95% bootstrap interval."""
    m, codes = _counts(months, event, horizon)
    table = np.zeros((horizon + 1, 4))
    np.add.at(table, (m, codes), 1)
    point = _cif_from_table(table)[-1, :2].sum()
    # resampling companies is the same as a multinomial draw over the count table
    rng = np.random.default_rng(seed)
    draws = rng.multinomial(len(m), (table / len(m)).ravel(), size=n_boot)
    boot = [_cif_from_table(t.reshape(table.shape).astype(float))[-1, :2].sum() for t in draws]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return point, lo, hi


def sector_hazard_ratios(cohort, sectors, reference="software"):
    """Cause-specific Cox model for exit, stratified by first-funding year.

    Stratifying compares companies only with others funded in the same year.
    """
    d = cohort[cohort.sector.isin(sectors)]
    x = pd.get_dummies(d.sector, dtype=float).drop(columns=reference)
    x["cohort"] = d.cohort
    x["months"] = d.months + 0.5  # events on the funding day need positive time
    x["exit"] = d.event.isin(["acquisition", "ipo"]).astype(int)
    fit = CoxPHFitter().fit(x, "months", "exit", strata=["cohort"])
    s = fit.summary
    return pd.DataFrame({"hr": s["exp(coef)"], "hr_lo": s["exp(coef) lower 95%"],
                         "hr_hi": s["exp(coef) upper 95%"], "hr_p": s["p"]})
