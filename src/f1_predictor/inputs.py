from __future__ import annotations

import pandas as pd

from f1_predictor.config import SEASON_LINEUPS_PATH, WEATHER_FORECAST_PATH


def load_weather_forecasts() -> pd.DataFrame:
    columns = [
        "season",
        "round",
        "forecast_air_temp",
        "forecast_track_temp",
        "forecast_humidity",
        "forecast_wind_speed",
        "forecast_rain_probability",
        "forecast_condition",
    ]
    if not WEATHER_FORECAST_PATH.exists():
        return pd.DataFrame(columns=columns)

    frame = pd.read_csv(WEATHER_FORECAST_PATH)
    for column in columns:
        if column not in frame.columns:
            frame[column] = pd.NA
    return frame[columns]


def load_season_lineups() -> pd.DataFrame:
    columns = [
        "season",
        "driverCode",
        "driverId",
        "givenName",
        "familyName",
        "driverName",
        "constructorId",
        "constructorName",
    ]
    if not SEASON_LINEUPS_PATH.exists():
        return pd.DataFrame(columns=columns)

    frame = pd.read_csv(SEASON_LINEUPS_PATH)
    for column in columns:
        if column not in frame.columns:
            frame[column] = pd.NA
    frame["driverCode"] = frame["driverCode"].fillna("").astype(str)
    return frame[columns]
