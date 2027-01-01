"""Step 2 - VALIDATE: stop the run if the data cannot be trusted."""
import pandas as pd


class DataError(ValueError):
    pass


def expected_periods(day):
    """Half-hours in a UK day: 48, but 46 or 50 when the clocks change."""
    a, b = (pd.Timestamp(day) + pd.Timedelta(days=d) for d in (0, 1))
    return int((b.tz_localize("Europe/London") - a.tz_localize("Europe/London")) / pd.Timedelta(minutes=30))


def validate(raw, now=None, max_missing=0.02, max_age_hours=12):
    """Return a small report, or raise DataError listing every failed check."""
    now = now if now is not None else pd.Timestamp.now(tz="UTC")
    px, bad = raw["prices"], []

    clash = int(px.drop_duplicates(["time", "price"])["time"].duplicated().sum())
    if clash:
        bad.append(f"{clash} half-hours have two different prices")
    # Negative prices are real in GB, so the allowed range is wide on both sides.
    if ((px["price"] < -1000) | (px["price"] > 6000)).any():
        bad.append("prices outside -1000..6000 GBP/MWh (unit change?)")

    good = px.dropna(subset=["price"]).drop_duplicates("time")["time"]
    days = good.dt.tz_convert("Europe/London").dt.tz_localize(None).dt.normalize()
    count = days.value_counts().reindex(pd.date_range(days.min(), days.max()), fill_value=0).iloc[1:-1]
    want = pd.Series([expected_periods(d) for d in count.index], index=count.index)
    missing = float((want - count).clip(lower=0).sum() / want.sum())
    if missing > max_missing:
        bad.append(f"{missing:.1%} of half-hours are missing")

    age = float((now - good.max()) / pd.Timedelta(hours=1))
    if age > max_age_hours:
        bad.append(f"latest price is {age:.0f} h old")
    if raw["weather"].drop(columns="time").isna().mean().max() > 0.1:
        bad.append("a weather column is more than 10% empty")

    if bad:
        raise DataError("Validation failed: " + "; ".join(bad))
    return {"rows": len(px), "missing_share": round(missing, 4), "age_hours": round(age, 1)}
