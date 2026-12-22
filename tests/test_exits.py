import numpy as np
import pandas as pd
import pytest
from lifelines import AalenJohansenFitter

from exits.data import SNAPSHOT, build_cohort
from exits.model import landmark_table, person_months, split
from exits.survival import cumulative_incidence, exit_probability

T = pd.Timestamp


def company(id, funded="2006-03-01", acquired=None, ipo=None, closed=None, **kw):
    row = dict(id=id, category_code="software", country_code="USA", funding_rounds=1,
               funding_total_usd=0.0, first_funding_at=T(funded), created_at=T("2007-06-01"),
               acquired_at=T(acquired), ipo_at=T(ipo), closed_at=T(closed),
               is_acquired=acquired is not None, is_ipo=ipo is not None,
               status="closed" if closed else "operating")
    return {**row, **kw}


def rounds_for(ids, extra=()):
    rows = [(f"r{i}", i, T("2006-03-01"), "series-a", 1e6) for i in ids] + list(extra)
    return pd.DataFrame(rows, columns=["funding_round_id", "object_id", "funded_at",
                                       "funding_round_type", "raised_amount_usd"])


INVEST = pd.DataFrame({"funding_round_id": ["ra", "late"], "investor_object_id": ["f1", "f2"]})


def test_cohort_uses_earliest_event_and_logs_drops():
    d, log = build_cohort(pd.DataFrame([
        company("a", ipo="2009-01-01", acquired="2011-01-01"),
        company("b"),
        company("undated", is_acquired=True),
        company("backwards", acquired="2005-01-01"),
        company("unfunded", funding_rounds=0),
    ]), 2005)
    d = d.set_index("id")
    assert list(d.index) == ["a", "b"]
    assert d.event.to_dict() == {"a": "ipo", "b": "none"}
    assert d.months["b"] == pytest.approx((SNAPSHOT - T("2006-03-01")).days / (365.25 / 12))
    assert d.funding_total_usd.isna().all()  # $0 is undisclosed
    assert log["dropped_undated_outcome"] == log["dropped_event_before_funding"] == 1


def test_cif_matches_lifelines():
    rng = np.random.default_rng(1)
    months = rng.integers(0, 60, 3000)
    event = rng.choice(["none", "acquisition", "ipo", "closed"], 3000, p=[.6, .2, .1, .1])
    ours = cumulative_incidence(months, event, 48)
    # lifelines breaks ties by jittering, so agreement is close rather than exact.
    # Same-month convention: events happen before censoring.
    t = months + np.where(event == "none", 0.9, 0.5)
    for code, name in enumerate(["acquisition", "ipo", "closed"], 1):
        ref = AalenJohansenFitter(calculate_variance=False, seed=0).fit(
            t, pd.Series(event).map({"none": 0, "acquisition": 1, "ipo": 2, "closed": 3}), code)
        assert ours[name].iloc[-1] == pytest.approx(
            ref.cumulative_density_.loc[:48].iloc[-1, 0], abs=0.003)


def test_cif_without_censoring_is_the_plain_proportion():
    p, lo, hi = exit_probability([1, 2, 3, 99], ["acquisition", "ipo", "closed", "none"], 12)
    assert p == pytest.approx(0.5) and lo <= p <= hi


def test_features_ignore_everything_after_the_landmark():
    d, _ = build_cohort(pd.DataFrame([company("a", acquired="2010-01-01")]), 2005)
    before = landmark_table(d, rounds_for("a"), INVEST)
    late = [("late", "a", T("2008-03-02"), "series-b", 9e7)]
    after = landmark_table(d, rounds_for("a", late), INVEST)
    pd.testing.assert_frame_equal(before, after)
    on_day = [("late", "a", T("2008-03-01"), "series-b", 9e7)]
    assert landmark_table(d, rounds_for("a", on_day), INVEST).rounds["a"] == 2


def test_companies_gone_by_the_landmark_are_excluded():
    d, _ = build_cohort(pd.DataFrame([
        company("a"), company("b", acquired="2007-01-01"), company("c", closed="2008-03-01")]), 2005)
    assert list(landmark_table(d, rounds_for("abc"), INVEST).index) == ["a"]


def test_training_never_sees_outcomes_after_the_prediction_date():
    d, _ = build_cohort(pd.DataFrame([
        company("a", funded="2005-03-01", acquired="2007-06-15"),
        company("b", funded="2005-03-01", acquired="2009-01-01"),
        company("t", funded="2006-03-01", acquired="2010-01-01"),
        company("u", funded="2006-03-01", acquired="2013-06-01")]), 2005)
    r = rounds_for("abtu")
    r["funded_at"] = r.object_id.map(d.set_index("id").first_funding_at)
    train, test, cutoff = split(landmark_table(d, r, INVEST), 2006, 5)
    pm = person_months(train, cutoff)
    assert pm.groupby(level=0).exit.sum().to_dict() == {"a": 1, "b": 0}
    assert (test.landmark >= cutoff).all() and not set(train.index) & set(test.index)
    assert test.y.to_dict() == {"t": 1, "u": 0}  # u exits after the 5-year window
