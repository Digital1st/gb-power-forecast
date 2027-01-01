import numpy as np
import pandas as pd
import pytest

from gbpower import config, evaluate, monitor, pipeline, registry
from gbpower.features import build
from gbpower.validate import DataError, expected_periods, validate


def fake(days=60):
    rng = np.random.default_rng(0)
    t = pd.date_range("2026-03-01", periods=days * 48, freq="30min", tz="UTC")
    hours = pd.date_range(t[0], t[-1] + pd.Timedelta(days=2), freq="h")
    wind = pd.Series(rng.normal(0, 1, len(hours)), hours).rolling(12, min_periods=1).mean() * 3 + 8
    price = 150 - 8 * wind.reindex(t, method="ffill").to_numpy() + 30 * np.sin(2 * np.pi * np.arange(len(t)) / 48)
    return {"prices": pd.DataFrame({"time": t, "price": price + rng.normal(0, 3, len(t)), "niv": rng.normal(0, 200, len(t))}),
            "extras": pd.DataFrame({"time": t[:-6], "wind": rng.uniform(0, 15000, len(t) - 6)}),
            "weather": pd.DataFrame({"time": hours, "wind_speed": wind.to_numpy()}),
            "holidays": pd.DataFrame({"date": ["2026-04-03"]})}


def check(raw):
    return validate(raw, now=raw["prices"]["time"].max())


def test_clock_change_days():
    assert [expected_periods(d) for d in ("2026-03-29", "2026-10-25", "2026-06-01")] == [46, 50, 48]


def test_good_data_passes():
    assert check(fake())["missing_share"] == 0


@pytest.mark.parametrize("damage", ["gap", "unit", "clash"])
def test_bad_data_stops_the_run(damage):
    raw = fake()
    px = raw["prices"]
    if damage == "gap":
        raw["prices"] = px.drop(index=range(200, 400))
    elif damage == "unit":
        px.loc[100, "price"] = 99999
    else:
        raw["prices"] = pd.concat([px, px.iloc[[5]].assign(price=1.0)])
    with pytest.raises(DataError):
        check(raw)


def test_features_never_see_the_future():
    a, b = fake(), fake()
    cut = a["prices"]["time"].iloc[1500]
    a["prices"].loc[1499, "price"] = b["prices"].loc[1499, "price"] = np.nan
    b["prices"].loc[b["prices"]["time"] > cut, ["price", "niv"]] = 9999
    b["extras"].loc[b["extras"]["time"] > cut, "wind"] = 9999
    pd.testing.assert_frame_equal(build(a)[0].loc[:cut], build(b)[0].loc[:cut])


def test_late_data_is_shifted():
    raw = fake()
    X, _, last_t = build(raw)
    assert X.loc[last_t].notna().all()
    assert X.loc[last_t, "wind_lag0"] == raw["extras"]["wind"].iloc[-1]


def test_split_is_in_time_order_with_a_gap():
    X, Y, _ = build(fake())
    train, val, test = (p[0].index for p in evaluate.split(X, Y))
    day = pd.Timedelta(days=1)
    assert val.min() - train.max() > day and test.min() - val.max() > day


def test_gate():
    m = {"mae": 50, "mae_yesterday": 60, "mae_last_price": 70}
    assert evaluate.gate(m)[0]
    assert not evaluate.gate({**m, "mae": 65})[0]
    assert not evaluate.gate(m, {"mae": 40}, {"mae": 45})[0]


def test_psi_sees_a_shift():
    x = np.random.default_rng(0).normal(size=5000)
    assert monitor.psi(x, x) < 0.01 and monitor.psi(x, x + 2) > 0.25


def test_all_six_steps(tmp_path, monkeypatch):
    for name in ("MODELS", "FORECASTS"):
        monkeypatch.setattr(config, name, tmp_path / name)
    for name, df in fake().items():
        df.to_csv(tmp_path / f"{name}.csv", index=False)
    fc = pipeline.run(tmp_path)
    assert fc is not None and len(fc) == config.H and fc["p_spike"].between(0, 1).all()
    pipeline.run(tmp_path)                    # a second run compares with the live model
    assert len(registry.read()["versions"]) == 2
    registry.rollback("v001")
    assert registry.live()[0] == "v001"
