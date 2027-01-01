"""Step 6 - MONITOR: is the live model still good, and have its inputs moved?"""
import numpy as np
import pandas as pd

from . import config

WATCH = ["p_lag0", "p_std48", "niv_lag0", "demand_lag0", "wind_lag0", "solar_lag0"]


def psi(reference, recent, bins=10):
    """Population Stability Index. Rule of thumb: above 0.25 is a clear shift."""
    ref, rec = (np.asarray(v, float) for v in (reference, recent))
    ref, rec = ref[~np.isnan(ref)], rec[~np.isnan(rec)]
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)[1:-1]))
    a, b = (np.clip(np.bincount(np.searchsorted(edges, v), minlength=len(edges) + 1) / len(v), 1e-3, None) for v in (ref, rec))
    return float(np.sum((b - a) * np.log(b / a)))


def input_drift(X_ref, X_recent):
    """Early warning: works before the true prices arrive."""
    return {c: round(psi(X_ref[c], X_recent[c]), 2) for c in WATCH if c in X_ref and X_recent[c].notna().any()}


def live_error(prices, version):
    """The real proof: compare the forecasts this model made with what then happened."""
    files = sorted(config.FORECASTS.glob(f"*_{version}.csv"))
    if not files:
        return None
    fc = pd.concat([pd.read_csv(f, parse_dates=["time"]) for f in files])
    fc = fc.merge(prices.drop_duplicates("time")[["time", "price"]], on="time").dropna()
    return {"rows": len(fc), "mae": round(float((fc["forecast"] - fc["price"]).abs().mean()), 1)} if len(fc) else None


def verdict(drift, error, test_mae, limit=0.25, worse=1.5):
    if error and error["rows"] >= 48 and error["mae"] > worse * test_mae:
        return "ALERT: live error is much higher than in testing. Check the pipeline, then retrain."
    moved = [c for c, v in drift.items() if v > limit]
    return f"WARNING: inputs moved ({', '.join(moved)}). Check the pipeline first." if moved else "OK"
