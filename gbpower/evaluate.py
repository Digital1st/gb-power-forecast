"""Step 4 - EVALUATE: is the new model better than simple guesses and the live model?"""
import numpy as np

from .config import H
from .features import yesterday
from .model import labels


def split(X, Y):
    """Past -> train, later -> validation, latest -> test, with a 24 h gap between them."""
    ok = X.notna().all(axis=1) & Y.notna().all(axis=1)
    X, Y = X[ok], Y[ok]
    a, b = int(len(X) * 0.8), int(len(X) * 0.9)
    return [(X.iloc[c], Y.iloc[c]) for c in (slice(0, a - H), slice(a, b - H), slice(b, None))]


def mae(a, b):
    return float(np.mean(np.abs(a - b)))


def score(model, X, Y, base_rates):
    pred, y, truth = model.predict(X), Y.to_numpy(), labels(X, Y)
    out = {"rows": len(X), "mae": mae(pred["price"], y), "mae_yesterday": mae(yesterday(X), y),
           "mae_last_price": mae(X[["p_lag0"]].to_numpy(), y)}
    hit = truth["spike"] == 1                 # the hard part: spikes only
    out["mae_on_spikes"] = mae(pred["price"][hit], y[hit]) if hit.any() else None
    for k, t in truth.items():                # Brier score: lower is better
        out[f"brier_{k}"] = float(np.mean((pred[k] - t) ** 2))
        out[f"brier_{k}_base"] = float(np.mean((base_rates[k] - t) ** 2))
    return out


def gate(new, live_same=None, new_same=None):
    """Promote only if the model beats both baselines and, where we can compare, the live model."""
    best = min(new["mae_yesterday"], new["mae_last_price"])
    if new["mae"] >= best:
        return False, f"MAE {new['mae']:.1f} does not beat the best baseline {best:.1f}"
    if live_same and new_same["mae"] >= live_same["mae"]:
        return False, f"MAE {new_same['mae']:.1f} does not beat the live model {live_same['mae']:.1f}"
    return True, f"MAE {new['mae']:.1f} beats the best baseline {best:.1f}"
