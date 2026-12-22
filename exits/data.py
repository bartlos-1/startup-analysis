"""Load the raw tables and build the funded-company cohort.

Everything is timed from a company's first recorded funding date and censored
at the end of the snapshot.
"""
from pathlib import Path
import shutil
import urllib.request
import zipfile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
URL = "https://www.kaggle.com/api/v1/datasets/download/justinas/startup-investments"
TABLES = ["objects", "acquisitions", "ipos", "funding_rounds", "investments"]
SNAPSHOT = pd.Timestamp("2013-12-12")  # latest event date in the data
DAYS_PER_MONTH = 365.25 / 12


def download():
    """Fetch the public Kaggle archive (120 MB) if any table is missing."""
    if all((RAW / f"{t}.csv").exists() for t in TABLES):
        return
    RAW.mkdir(parents=True, exist_ok=True)
    archive = RAW / "startup-investments.zip"
    with urllib.request.urlopen(URL) as src, open(archive, "wb") as dst:
        shutil.copyfileobj(src, dst)
    with zipfile.ZipFile(archive) as z:
        for t in TABLES:
            z.extract(f"{t}.csv", RAW)
    archive.unlink()


def _dates(s):
    return pd.to_datetime(s, errors="coerce")


def load_raw():
    """Return (companies, rounds, investments), one row per entity."""
    download()
    cols = ["id", "entity_type", "category_code", "status", "closed_at", "country_code",
            "first_funding_at", "funding_rounds", "funding_total_usd", "created_at"]
    # objects.csv is 285 MB, mostly descriptions we never use, so cache the slim version
    cache = ROOT / "data" / "companies.pkl"
    source = RAW / "objects.csv"
    if cache.exists() and cache.stat().st_mtime > source.stat().st_mtime:
        companies = pd.read_pickle(cache)
    else:
        obj = pd.read_csv(source, usecols=cols, low_memory=False)
        companies = obj[obj.entity_type == "Company"].drop(columns="entity_type")
        for c in ["closed_at", "first_funding_at", "created_at"]:
            companies[c] = _dates(companies[c])
        companies.to_pickle(cache)

    acq = pd.read_csv(RAW / "acquisitions.csv", usecols=["acquired_object_id", "acquired_at"])
    ipo = pd.read_csv(RAW / "ipos.csv", usecols=["object_id", "public_at"])
    acq["acquired_at"], ipo["public_at"] = _dates(acq.acquired_at), _dates(ipo.public_at)
    companies["is_acquired"] = companies.id.isin(acq.acquired_object_id)
    companies["is_ipo"] = companies.id.isin(ipo.object_id)
    companies["acquired_at"] = companies.id.map(acq.groupby("acquired_object_id").acquired_at.min())
    companies["ipo_at"] = companies.id.map(ipo.groupby("object_id").public_at.min())

    rounds = pd.read_csv(RAW / "funding_rounds.csv", usecols=[
        "funding_round_id", "object_id", "funded_at", "funding_round_type", "raised_amount_usd"])
    rounds["funded_at"] = _dates(rounds.funded_at)
    # 0 means "not disclosed" here, not "raised nothing"
    rounds["raised_amount_usd"] = rounds.raised_amount_usd.replace(0, np.nan)
    investments = pd.read_csv(RAW / "investments.csv",
                              usecols=["funding_round_id", "investor_object_id"])
    return companies, rounds, investments


def build_cohort(companies, first_year, last_year=2013):
    """Funded companies with a dated first round, and why others were dropped.

    `event` is the earliest of acquisition, ipo or closed; otherwise "none",
    meaning still operating at the snapshot (censored).
    """
    d = companies[(companies.funding_rounds > 0) | (companies.funding_total_usd > 0)].copy()
    log = {"funded": len(d)}
    d["funding_total_usd"] = d.funding_total_usd.replace(0, np.nan)

    keep = d.first_funding_at.dt.year.between(first_year, last_year)
    log["dropped_no_date_or_outside_years"] = int((~keep).sum())
    d = d[keep]

    undated = ((d.is_acquired & d.acquired_at.isna()) | (d.is_ipo & d.ipo_at.isna())
               | ((d.status == "closed") & d.closed_at.isna()))
    log["dropped_undated_outcome"] = int(undated.sum())
    d = d[~undated]

    times = d[["acquired_at", "ipo_at", "closed_at"]].set_axis(
        ["acquisition", "ipo", "closed"], axis=1)
    d["event_at"] = times.min(axis=1)
    d["event"] = "none"
    for name in times:
        d.loc[times[name].notna() & (times[name] == d.event_at), "event"] = name

    early = d.event_at < d.first_funding_at
    log["dropped_event_before_funding"] = int(early.sum())
    d = d[~early].copy()

    end = d.event_at.fillna(SNAPSHOT).clip(upper=SNAPSHOT)
    d["months"] = ((end - d.first_funding_at).dt.days / DAYS_PER_MONTH).clip(lower=0)
    d["sector"] = d.category_code.fillna("unknown")
    d["cohort"] = d.first_funding_at.dt.year
    log["cohort"] = len(d)
    return d.reset_index(drop=True), log
