"""All settings in one place, so a run can be repeated."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW, MODELS, FORECASTS = ROOT / "data" / "raw", ROOT / "models", ROOT / "forecasts"

SEED = 0
DAYS_HISTORY = 730      # 2 years of history
H = 48                  # horizon: 48 half-hours = 24 h
LAGS = 48               # price lags (24 h)
SPIKE_MULT = 1.5        # spike = price above 1.5 x the median of the last 7 days
NEG = 0.0               # negative price threshold
MAX_EPOCHS = 100
LOCS = {"London": (51.51, -0.13), "Manchester": (53.48, -2.24), "Glasgow": (55.86, -4.25),
        "NorthSea": (54.50, 2.00), "Cornwall": (50.40, -4.90)}
WX_VARS = "temperature_2m,wind_speed_10m,shortwave_radiation,cloud_cover"
ELEXON = "https://data.elexon.co.uk/bmrs/api/v1"
