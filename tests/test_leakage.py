import numpy as np

from nvda.features import FEATURES, build_features, labelled
from nvda.model import train
from conftest import make_bars


def test_features_do_not_use_future(bars):
    full = build_features(bars)
    cut = 300
    partial = build_features(bars.iloc[:cut])
    # features of row t must be identical whether or not later rows exist
    np.testing.assert_allclose(full[FEATURES].iloc[:cut].values, partial[FEATURES].values, equal_nan=True)


def test_label_is_next_close_and_last_row_unlabelled(bars):
    f = build_features(bars)
    c = bars["close"].values
    assert f["label"].iloc[0] == float(c[1] > c[0])
    assert np.isnan(f["label"].iloc[-1])
    assert f["label_date"].iloc[0] == bars["date"].iloc[1]


def test_ties_are_down():
    b = make_bars(30)
    b.loc[11, ["open", "high", "low", "close"]] = b.loc[10, ["open", "high", "low", "close"]].values
    assert build_features(b)["label"].iloc[10] == 0.0


def test_training_cutoff_never_exceeds_visible_data(bars):
    r = train(bars)
    assert r.trained_through <= bars["date"].iloc[-1]
    assert r.trained_through == bars["date"].iloc[-1]  # last label comes from the final visible close
    lab = labelled(build_features(bars))
    assert lab["date"].iloc[-1] == bars["date"].iloc[-2]  # final visible row never fitted


def test_holdout_is_chronologically_after_training(bars):
    r = train(bars)
    lab = labelled(build_features(bars))
    split_date = r.holdout_dates[0]
    assert all(d >= split_date for d in r.holdout_dates)
    assert len(r.holdout_dates) == r.params["holdout"]
    assert r.holdout_dates[-1] == lab["date"].iloc[-1]
