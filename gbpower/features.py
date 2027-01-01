"""Turn raw data into model inputs, using only what is known at forecast time."""
import numpy as np
import pandas as pd

from .config import H, LAGS, NEG, SPIKE_MULT

HALF_HOUR = pd.Timedelta(minutes=30)


def build(raw):
    """Return X (features), Y (the next 48 prices) and the time of the latest price."""
    def ts(name):
        return raw[name].drop_duplicates("time").set_index("time").sort_index().astype(float)
    px, extras, wx = ts("prices"), ts("extras"), ts("weather")
    hol = set(pd.to_datetime(raw["holidays"]["date"]).dt.date)

    last_t = px["price"].dropna().index.max()
    idx = pd.date_range(px.index.min(), last_t + H * HALF_HOUR, freq="30min")
    actual = px["price"].reindex(idx)
    p = actual.ffill(limit=4)                 # forward fill only: interpolation would look ahead
    p[idx > last_t] = np.nan

    r48, r336 = p.rolling(48), p.rolling(336)
    F = {f"p_lag{k}": p.shift(k) for k in range(LAGS)}
    for h in range(1, H + 1):
        F[f"p_yday_h{h}"] = p.shift(48 - h)   # same half-hour yesterday
        F[f"p_week_h{h}"] = p.shift(336 - h)  # same half-hour last week
    F.update(p_mean48=r48.mean(), p_std48=r48.std(), p_max48=r48.max(), p_min48=r48.min(),
             p_mean336=r336.mean(), p_med336=r336.median())
    spike = (p > SPIKE_MULT * F["p_med336"]).astype(float)
    F.update(spike_frac48=spike.rolling(48).mean(), spike_frac336=spike.rolling(336).mean(),
             neg_frac48=(p < NEG).astype(float).rolling(48).mean())

    system = {**({"niv": px["niv"]} if "niv" in px else {}), **{c: extras[c] for c in extras}}
    for c, s in system.items():
        s = s.reindex(idx)
        newest = s.loc[:last_t].last_valid_index()
        if newest is None:
            continue
        # Wind, solar and demand are published late. Shift them by that delay in training too,
        # so the model never learns from a value it would not have had in real life.
        s = s.ffill(limit=4).shift(int((last_t - newest) / HALF_HOUR))
        for k in range(12):
            F[f"{c}_lag{k}"] = s.shift(k)

    w = wx.reindex(wx.index.union(idx)).interpolate(limit=6).reindex(idx)
    for c in w:                               # weather at the target hours
        for h in range(4, H + 1, 4):
            F[f"{c}_h{h}"] = w[c].shift(-h)

    uk = idx.tz_convert("Europe/London")
    for name, value, period in (("tod", uk.hour * 2 + uk.minute // 30, 48), ("dow", uk.dayofweek, 7), ("mon", uk.month, 12)):
        angle = 2 * np.pi * np.asarray(value) / period
        F[f"{name}_sin"], F[f"{name}_cos"] = np.sin(angle), np.cos(angle)
    F["hol_today"] = np.array([d in hol for d in uk.date], float)
    F["hol_tomorrow"] = np.array([d in hol for d in (uk + pd.Timedelta(days=1)).date], float)

    Y = pd.DataFrame({h: actual.shift(-h) for h in range(1, H + 1)}, index=idx)
    return pd.DataFrame(F, index=idx), Y, last_t


def yesterday(X):
    """Simple baseline: the same half-hour one day earlier."""
    return X[[f"p_yday_h{h}" for h in range(1, H + 1)]].to_numpy()


def anchor(X):
    """The starting point the network corrects: half latest price, half yesterday."""
    return 0.5 * X[["p_lag0"]].to_numpy() + 0.5 * yesterday(X)
