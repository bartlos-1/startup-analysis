"""python -m exits.run [survival] [model_5y] [model_3y] [figures]   (no arguments = everything)

Each step writes its results to reports/, so the first three can run in parallel.
"""
import json
import sys

import numpy as np
import pandas as pd

from .data import ROOT, build_cohort, load_raw
from .model import evaluate, landmark_table
from .survival import cumulative_incidence, exit_probability, sector_hazard_ratios

REPORTS = ROOT / "reports"
MIN_SECTOR = 300          # funded companies needed to report a sector
HORIZON = 60              # months
SPLITS = {"model_5y": (2006, 5), "model_3y": (2008, 3)}  # latest full test cohort for each horizon


def _save(name, obj):
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / f"{name}.json").write_text(json.dumps(obj, indent=2, default=float) + "\n")


def run_survival():
    companies, *_ = load_raw()
    cohort, log = build_cohort(companies, 2005)
    log["events"] = cohort.event.value_counts().to_dict()

    v1 = companies.assign(exit=companies.is_acquired | companies.is_ipo,
                          funded=(companies.funding_rounds > 0) | (companies.funding_total_usd > 0))
    sizes = cohort.sector.value_counts()
    names = [s for s in sizes.index[sizes >= MIN_SECTOR] if s not in ("other", "unknown")]
    rows = []
    for s in names:
        c, a = cohort[cohort.sector == s], v1[v1.category_code == s]
        p, lo, hi = exit_probability(c.months, c.event, HORIZON)
        cif = cumulative_incidence(c.months, c.event, HORIZON).iloc[-1]
        rows.append({"sector": s, "n": len(c), "v1_rate": a.exit.mean(),
                     "funded_rate": a[a.funded].exit.mean(), "exit_5y": p, "lo": lo, "hi": hi,
                     **{f"{k}_5y": v for k, v in cif.items()}})
    t = pd.DataFrame(rows).set_index("sector")
    t = t.join(sector_hazard_ratios(cohort, names)).sort_values("exit_5y", ascending=False)
    t.round(4).to_csv(REPORTS / "sectors.csv")

    def spread(col):  # SD of log-odds: how far apart sectors look, whatever the average level
        return float(np.std(np.log(t[col] / (1 - t[col]))))

    overall = cumulative_incidence(cohort.months, cohort.event, 84)
    overall.round(5).to_csv(REPORTS / "cumulative_incidence.csv")
    by_period = {}
    for label, years in {"2005-2007": (2005, 2007), "2008-2010": (2008, 2010)}.items():
        c = cohort[cohort.cohort.between(*years)]
        by_period[label] = exit_probability(c.months, c.event, 36)
    _save("survival", {
        "cohort": log, "overall_exit_5y": exit_probability(cohort.months, cohort.event, HORIZON),
        "closed_5y": overall.closed[HORIZON], "exit_3y_by_funding_year": by_period,
        "sector_spread_log_odds": {c: spread(c) for c in ["v1_rate", "funded_rate", "exit_5y"]},
        "rank_correlation_v1_vs_exit_5y": t.v1_rate.corr(t.exit_5y, method="spearman"),
        "rank_correlation_funded_vs_exit_5y": t.funded_rate.corr(t.exit_5y, method="spearman")})


def run_model(name):
    companies, rounds, investments = load_raw()
    cohort, log = build_cohort(companies, 2000)
    table = landmark_table(cohort, rounds, investments)
    out, test = evaluate(table, *SPLITS[name])
    out["exit_rate_by_rounds"] = test.groupby(test["rounds"].clip(upper=4)).y.agg(
        ["size", "mean"]).to_dict("index")
    q = pd.qcut(test.p, 5, labels=False)
    out["calibration_quintiles"] = test.groupby(q).agg(
        predicted=("p", "mean"), observed=("y", "mean"), n=("y", "size")).to_dict("records")
    _save(name, out)


def main(steps):
    for step in steps or ["survival", *SPLITS, "figures"]:
        if step == "survival":
            run_survival()
        elif step in SPLITS:
            run_model(step)
        elif step == "figures":
            from .figures import draw_all
            draw_all(REPORTS)
        else:
            sys.exit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
