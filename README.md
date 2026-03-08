# F1 Predictor

This project builds a simple Formula 1 race winner prediction pipeline using historical results from FastF1's Jolpica/Ergast interface.

## What it does

- downloads historical race results
- builds driver-race features using only pre-race information
- trains a win probability model
- predicts the most likely winner for a target race

## Quick start

```powershell
cd C:\Users\PRIYANSH\f1_predictor
pip install -e .
python -m f1_predictor.cli fetch-data --start-season 2021 --end-season 2025
python -m f1_predictor.cli build-dataset
python -m f1_predictor.cli train-model
python -m f1_predictor.cli predict-race --season 2025 --round-number 24
```

## Notes

- The first version uses historical race results and standings-derived features.
- Predictions are probabilistic and should be treated as a ranking, not certainty.
- You can extend this later with qualifying, weather, practice pace, and telemetry.
- Pulling much older history is possible, but Jolpica rate limiting makes `2021-2025` a better default starting range.
