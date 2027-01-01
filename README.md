# GB power price forecaster

Forecasts the next 24 hours of the GB electricity imbalance price, per half-hour,
with the probability of a price spike and of a negative price.

The model is simple on purpose. The point of the repo is the full life cycle around it.

| Step | File | What it does |
|---|---|---|
| 1. Ingest | `ingest.py` | Downloads the data and keeps a dated raw copy |
| 2. Validate | `validate.py` | Stops the run on gaps, conflicts, wrong units or old data |
| 3. Train | `features.py`, `model.py` | Builds features known at forecast time, fits a neural network |
| 4. Evaluate | `evaluate.py` | Tests on later, unseen data against two simple baselines and the live model |
| 5. Register | `registry.py` | Saves a version with metrics and a data fingerprint, supports rollback |
| 6. Monitor | `monitor.py` | Tracks input drift and the real error of past forecasts |

## Run

```bash
pip install -r requirements.txt
python -m pytest
python -m gbpower.pipeline
```

Repeat an old run on the same data: `python -m gbpower.pipeline --snapshot data/raw/<folder>`

## Design decisions

- **No leakage.** Wind, solar and demand are published late, so they are shifted by the same
  delay in training. A test changes the future and checks that no feature moves.
- **Predict the change, not the level.** The first version predicted the price itself and
  collapsed to the two-year average when prices rose.
- **Relative spikes.** A spike is a price above 1.5 x the 7-day median. A fixed limit of
  150 GBP/MWh stopped meaning "spike" once the whole market moved up.
- **A gate before release.** A model that does not beat the baselines is saved but never goes live.

## Results

An early prototype (Nov 2026) had a test MAE of 56.9 GBP/MWh against 59.7 for
"same half-hour yesterday", about 5% better. The code has changed since, so run the pipeline for current numbers.

## Limits

- Gas price, a main driver of the price level, is not a feature yet.
- Training uses actual past weather in place of past forecasts, so test scores are slightly optimistic.
- One time split, not walk-forward validation.

## Data

Elexon Insights API, Open-Meteo (the free tier is for non-commercial use), gov.uk bank holidays.
