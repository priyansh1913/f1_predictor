from __future__ import annotations

from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = ROOT_DIR / "models"

RAW_RESULTS_PATH = RAW_DIR / "race_results.csv"
RAW_WEEKEND_FEATURES_PATH = RAW_DIR / "weekend_session_features.csv"
GRID_PENALTIES_PATH = RAW_DIR / "grid_penalties.csv"
WEATHER_FORECAST_PATH = RAW_DIR / "weather_forecasts.csv"
SEASON_LINEUPS_PATH = RAW_DIR / "season_lineups.csv"
FEATURES_PATH = PROCESSED_DIR / "driver_race_features.csv"
MODEL_PATH = MODELS_DIR / "winner_model.joblib"

CIRCUIT_METADATA_PATH = RAW_DIR / "circuit_metadata.csv"
STRATEGY_PRIORS_PATH = RAW_DIR / "strategy_priors.csv"
