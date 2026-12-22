"""Deterministic synthetic FRED data so the Macro page can be run without network (used for regression tests)."""
import numpy as np
import pandas as pd

BASES = {"DTWEXAFEGS": (120, 0.15, "B"), "DGS10": (4.0, 0.03, "B"), "WALCL": (8.0e6, 2.0e4, "W"),
         "RRPONTSYD": (500.0, 10.0, "B"), "WTREGEN": (7.0e5, 1.5e4, "W"), "BAMLH0A0HYM2": (3.5, 0.05, "B")}


def synthetic_observations(series_id, seed_shift=0, drift=0.0):
    base, step, freq = BASES[series_id]
    rng = np.random.default_rng(abs(hash(series_id)) % (2**32) if False else sum(map(ord, series_id)) + seed_shift)
    idx = pd.bdate_range("2015-01-01", pd.Timestamp.today().normalize()) if freq == "B" else \
        pd.date_range("2015-01-07", pd.Timestamp.today().normalize(), freq="W-WED")
    vals = base + np.cumsum(rng.normal(drift * step, step, len(idx)))
    return [{"date": d.strftime("%Y-%m-%d"), "value": f"{v:.4f}"} for d, v in zip(idx, vals)]


class FakeResp:
    def __init__(self, payload):
        self._p = payload

    def raise_for_status(self):
        pass

    def json(self):
        return self._p


def fake_get_factory(seed_shift=0, drift=0.0):
    def fake_get(url, params=None, timeout=None, **kw):
        return FakeResp({"observations": synthetic_observations(params["series_id"], seed_shift, drift)})
    return fake_get
