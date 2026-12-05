import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def make_bars(n=400, seed=0, start="2016-01-04"):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, periods=n)
    c = 100 * np.exp(np.cumsum(rng.normal(0.0005, 0.02, n)))
    o = c * np.exp(rng.normal(0, 0.005, n))
    hi = np.maximum(o, c) * (1 + np.abs(rng.normal(0, 0.005, n)))
    lo = np.minimum(o, c) * (1 - np.abs(rng.normal(0, 0.005, n)))
    v = rng.integers(5_000_000, 20_000_000, n)
    return pd.DataFrame({"date": dates.strftime("%Y-%m-%d"), "open": o.round(4), "high": hi.round(4),
                         "low": lo.round(4), "close": c.round(4), "volume": v})


@pytest.fixture
def bars():
    return make_bars()


@pytest.fixture
def csv_path(tmp_path, bars):
    p = tmp_path / "nvda.csv"
    bars.to_csv(p, index=False)
    return p
