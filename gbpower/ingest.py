"""Step 1 - INGEST: download the data and keep an untouched, dated copy."""
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import requests

from .config import DAYS_HISTORY, ELEXON, LOCS, RAW, WX_VARS

NAMES = ("prices", "extras", "weather", "holidays")


def get_json(url, params=None, tries=3):
    for i in range(tries):
        try:
            r = requests.get(url, params=params, timeout=60)
            if r.status_code == 200:
                return r.json()
            if r.status_code in (400, 404):
                return None
        except (requests.RequestException, ValueError):
            pass
        time.sleep(1 + i)
    return None


def rows(j):
    if j is None:
        return []
    return j.get("data", []) if isinstance(j, dict) else j


def fetch_prices(start, today):
    """System price and net imbalance volume, one call per day."""
    def day(d):
        return rows(get_json(f"{ELEXON}/balancing/settlement/system-prices/{d:%Y-%m-%d}", {"format": "json"}))
    with ThreadPoolExecutor(8) as ex:
        px = pd.DataFrame([r for d in ex.map(day, pd.date_range(start, today, freq="D")) for r in d])
    if px.empty:
        raise RuntimeError("No price data from Elexon - check the API or the internet connection")
    col = "systemSellPrice" if "systemSellPrice" in px else "systemBuyPrice"
    px = px.rename(columns={col: "price", "netImbalanceVolume": "niv", "startTime": "time"})
    return px[[c for c in ("time", "price", "niv") if c in px]]


def fetch_chunked(path, params_fn, start, today):
    step = pd.Timedelta(days=7)
    starts = list(pd.date_range(start, today, freq=step))
    first = rows(get_json(ELEXON + path, params_fn(starts[0], starts[0] + step)))
    if not first:
        return pd.DataFrame()
    with ThreadPoolExecutor(6) as ex:
        rest = ex.map(lambda s: rows(get_json(ELEXON + path, params_fn(s, s + step))), starts[1:])
        return pd.DataFrame(first + [r for chunk in rest for r in chunk])


def fetch_extras(start, today):
    """Demand, wind and solar. Optional: skipped if an endpoint does not answer."""
    out = []
    d = fetch_chunked("/demand/outturn", lambda s, e: {
        "settlementDateFrom": f"{s:%Y-%m-%d}", "settlementDateTo": f"{e:%Y-%m-%d}", "format": "json"}, start, today)
    if {"startTime", "initialDemandOutturn"} <= set(d.columns):
        out.append(d.groupby("startTime")["initialDemandOutturn"].mean().rename("demand"))
    g = fetch_chunked("/generation/actual/per-type/wind-and-solar", lambda s, e: {
        "from": f"{s:%Y-%m-%dT%H:%MZ}", "to": f"{e:%Y-%m-%dT%H:%MZ}", "format": "json"}, start, today)
    if {"startTime", "psrType", "quantity"} <= set(g.columns):
        g = g.drop_duplicates(["startTime", "psrType"])
        kind = np.where(g["psrType"].str.contains("Wind", case=False), "wind", "solar")
        out.append(g.assign(kind=kind).pivot_table(index="startTime", columns="kind", values="quantity", aggfunc="sum"))
    if not out:
        return pd.DataFrame({"time": []})
    return pd.concat(out, axis=1).rename_axis("time").reset_index()


def fetch_weather(start, today):
    def call(url, params):
        j = get_json(url, {**params, "hourly": WX_VARS,
                           "latitude": ",".join(str(v[0]) for v in LOCS.values()),
                           "longitude": ",".join(str(v[1]) for v in LOCS.values())})
        if j is None:
            return pd.DataFrame()
        j = j if isinstance(j, list) else [j]
        return pd.concat([pd.DataFrame(w["hourly"]).set_index("time").add_suffix(f"_{n}") for n, w in zip(LOCS, j)], axis=1)
    past = call("https://archive-api.open-meteo.com/v1/archive",
                {"start_date": f"{start:%Y-%m-%d}", "end_date": f"{today - pd.Timedelta(days=6):%Y-%m-%d}"})
    ahead = call("https://api.open-meteo.com/v1/forecast", {"past_days": 14, "forecast_days": 3})
    wx = past.combine_first(ahead) if len(past) else ahead
    if wx.empty:
        raise RuntimeError("No weather data from Open-Meteo")
    return wx.rename_axis("time").reset_index()


def fetch_holidays():
    j = get_json("https://www.gov.uk/bank-holidays.json")
    return pd.DataFrame({"date": [e["date"] for e in j["england-and-wales"]["events"]] if j else []})


def ingest(days=DAYS_HISTORY):
    """Download everything, save it as-is, return the folder."""
    now = pd.Timestamp.now(tz="UTC")
    today = now.normalize()
    start = today - pd.Timedelta(days=days)
    frames = (fetch_prices(start, today), fetch_extras(start, today), fetch_weather(start, today), fetch_holidays())
    folder = RAW / f"{now:%Y%m%dT%H%M%SZ}"
    folder.mkdir(parents=True)
    for name, df in zip(NAMES, frames):
        df.to_csv(folder / f"{name}.csv", index=False)
    return folder


def load(folder):
    """Read a saved copy. Any old run can be repeated from its folder."""
    out = {n: pd.read_csv(folder / f"{n}.csv") for n in NAMES}
    for n in NAMES[:3]:
        out[n]["time"] = pd.to_datetime(out[n]["time"], utc=True, format="ISO8601")
    return out
