"""Run all six steps:  python -m gbpower.pipeline"""
import argparse
import hashlib
from pathlib import Path

import pandas as pd

from . import config, evaluate, monitor, registry
from .features import HALF_HOUR, build
from .ingest import ingest, load
from .model import Forecaster, labels
from .validate import validate


def fingerprint(folder):
    h = hashlib.sha256()
    for f in sorted(folder.glob("*.csv")):
        h.update(f.read_bytes())
    return h.hexdigest()[:12]


def compare_with_live(live, candidate, test, rates):
    """Score both models on rows the live model has never seen, or return nothing."""
    X, Y = test
    new = X.index > pd.Timestamp(live[2]["data_end"])
    if new.sum() < 336:
        print("   under 7 days of data the live model has not seen: baselines only")
        return None, None
    return (evaluate.score(m, X[new], Y[new], rates) for m in (live[1], candidate))


def run(snapshot=None, days=config.DAYS_HISTORY):
    print("1/6 INGEST")
    folder = Path(snapshot) if snapshot else ingest(days)
    raw = load(folder)
    print("   saved copy:", folder)

    print("2/6 VALIDATE")
    print("  ", validate(raw, now=raw["prices"]["time"].max() if snapshot else None))

    X, Y, last_t = build(raw)
    train, val, test = parts = evaluate.split(X, Y)
    print(f"3/6 TRAIN: {X.shape[1]} features, {len(train[0])} rows")
    candidate = Forecaster()
    epochs = candidate.fit(*train, *val)

    print("4/6 EVALUATE on the latest 10%, never seen in training")
    rates = {k: float(t.mean()) for k, t in labels(*train).items()}
    metrics = evaluate.score(candidate, *test, rates)
    for k, v in metrics.items():
        print(f"   {k:18s} {v if v is None else round(v, 4)}")
    live = registry.live()
    ok, why = evaluate.gate(metrics, *(compare_with_live(live, candidate, test, rates) if live else ()))
    print("   PROMOTE:" if ok else "   REJECT:", why)

    print("5/6 REGISTER")
    X_all, Y_all = (pd.concat([p[i] for p in parts]) for i in (0, 1))
    final = candidate
    if ok:                                    # it passed on unseen data, so now learn the newest data too
        final = Forecaster()
        final.fit(X_all, Y_all, epochs=epochs)
        final.prep["calibration"] = candidate.prep["calibration"]
    meta = {"created": f"{pd.Timestamp.now(tz='UTC'):%Y-%m-%d %H:%M}", "data_version": fingerprint(folder),
            "data_end": str(X_all.index.max() + config.H * HALF_HOUR), "epochs": epochs,
            "metrics": metrics, "promoted": ok, "reason": why}
    version = registry.register(final, meta, promote=ok)
    live = registry.live()
    print(f"   saved {version}, live model: {live[0] if live else 'none'}")
    if not live:
        print("   No model has passed the gate yet, so there is no forecast.")
        return None

    print("6/6 MONITOR")
    name, model, live_meta = live
    drift = monitor.input_drift(X_all, X.loc[:last_t].iloc[-336:])
    error = monitor.live_error(raw["prices"], name)
    print("   input drift (PSI):", drift)
    print("   live error:", error or "no past forecasts to check yet")
    print("  ", monitor.verdict(drift, error, live_meta["metrics"]["mae"]))

    out = model.predict(X.loc[[last_t]])
    fc = pd.DataFrame({"time": pd.date_range(last_t, periods=config.H + 1, freq="30min")[1:],
                       "forecast": out["price"][0].round(1), "p_spike": out["spike"][0].round(3),
                       "p_negative": out["neg"][0].round(3)})
    config.FORECASTS.mkdir(exist_ok=True)
    fc.to_csv(config.FORECASTS / f"{last_t:%Y%m%dT%H%M}_{name}.csv", index=False)
    print(f"\nNext 24 h in GBP/MWh (spike = above {config.SPIKE_MULT * X.loc[last_t, 'p_med336']:.0f})")
    print(fc.assign(time=fc["time"].dt.tz_convert("Europe/London").dt.strftime("%a %H:%M")).to_string(index=False))
    return fc


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--snapshot", help="repeat a run on a saved data folder instead of downloading")
    ap.add_argument("--days", type=int, default=config.DAYS_HISTORY)
    a = ap.parse_args()
    run(a.snapshot, a.days)
