from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import json
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import urlopen

import pandas as pd
from fastf1.ergast import Ergast

from f1_predictor.config import (
    CIRCUIT_METADATA_PATH,
    SEASON_LINEUPS_PATH,
    STRATEGY_PRIORS_PATH,
    WEATHER_FORECAST_PATH,
)


WEATHER_COLUMNS = [
    "season",
    "round",
    "forecast_air_temp",
    "forecast_track_temp",
    "forecast_humidity",
    "forecast_wind_speed",
    "forecast_rain_probability",
    "forecast_condition",
]
CIRCUIT_METADATA_COLUMNS = [
    "circuitId",
    "pit_loss_seconds",
    "overtaking_factor",
    "safety_car_rate",
    "track_position_factor",
    "default_stop_count",
    "metadata_source",
]
STRATEGY_PRIOR_COLUMNS = [
    "circuitId",
    "soft_strategy_bias",
    "medium_strategy_bias",
    "hard_strategy_bias",
    "two_stop_bias",
    "street_track_flag",
]

LINEUP_COLUMNS = [
    "season",
    "driverCode",
    "driverId",
    "givenName",
    "familyName",
    "driverName",
    "constructorId",
    "constructorName",
]
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
FORECAST_HOURLY_VARS = [
    "temperature_2m",
    "relative_humidity_2m",
    "wind_speed_10m",
    "precipitation_probability",
    "weather_code",
    "shortwave_radiation",
]
ARCHIVE_HOURLY_VARS = [
    "temperature_2m",
    "relative_humidity_2m",
    "wind_speed_10m",
    "precipitation",
    "weather_code",
    "shortwave_radiation",
]


@dataclass(frozen=True)
class WeatherFetchSummary:
    start_season: int
    end_season: int
    row_count: int
    output_path: str


def load_weather_forecasts() -> pd.DataFrame:
    if not WEATHER_FORECAST_PATH.exists():
        return pd.DataFrame(columns=WEATHER_COLUMNS)

    frame = pd.read_csv(WEATHER_FORECAST_PATH)
    for column in WEATHER_COLUMNS:
        if column not in frame.columns:
            frame[column] = pd.NA
    return frame[WEATHER_COLUMNS]


def load_circuit_metadata() -> pd.DataFrame:
    if not CIRCUIT_METADATA_PATH.exists():
        return pd.DataFrame(columns=CIRCUIT_METADATA_COLUMNS)

    frame = pd.read_csv(CIRCUIT_METADATA_PATH)
    for column in CIRCUIT_METADATA_COLUMNS:
        if column not in frame.columns:
            frame[column] = pd.NA
    frame["circuitId"] = frame["circuitId"].fillna("").astype(str)
    return frame[CIRCUIT_METADATA_COLUMNS]


def load_strategy_priors() -> pd.DataFrame:
    if not STRATEGY_PRIORS_PATH.exists():
        return pd.DataFrame(columns=STRATEGY_PRIOR_COLUMNS)

    frame = pd.read_csv(STRATEGY_PRIORS_PATH)
    for column in STRATEGY_PRIOR_COLUMNS:
        if column not in frame.columns:
            frame[column] = pd.NA
    frame["circuitId"] = frame["circuitId"].fillna("").astype(str)
    return frame[STRATEGY_PRIOR_COLUMNS]


def load_season_lineups() -> pd.DataFrame:
    if not SEASON_LINEUPS_PATH.exists():
        return pd.DataFrame(columns=LINEUP_COLUMNS)

    frame = pd.read_csv(SEASON_LINEUPS_PATH)
    for column in LINEUP_COLUMNS:
        if column not in frame.columns:
            frame[column] = pd.NA
    frame["driverCode"] = frame["driverCode"].fillna("").astype(str)
    return frame[LINEUP_COLUMNS]


def fetch_weather_forecasts(
    start_season: int,
    end_season: int,
    round_number: int | None = None,
    overwrite: bool = False,
) -> WeatherFetchSummary:
    if start_season > end_season:
        raise ValueError("start_season must be less than or equal to end_season")

    existing = load_weather_forecasts()
    if existing.empty:
        existing_keys: set[tuple[int, int]] = set()
    else:
        existing_keys = set(map(tuple, existing[["season", "round"]].drop_duplicates().itertuples(index=False, name=None)))

    ergast = Ergast(result_type="pandas", auto_cast=True)
    rows: list[dict[str, object]] = []

    for season in range(start_season, end_season + 1):
        schedule = ergast.get_race_schedule(season=season, limit=1000)
        if schedule.empty:
            continue
        if round_number is not None:
            schedule = schedule[schedule["round"] == round_number].copy()
        for _, race in schedule.sort_values("round").iterrows():
            key = (int(race["season"]), int(race["round"]))
            if not overwrite and key in existing_keys:
                continue
            rows.append(_fetch_single_race_weather(race))

    new_rows = pd.DataFrame(rows, columns=WEATHER_COLUMNS) if rows else pd.DataFrame(columns=WEATHER_COLUMNS)
    combined = new_rows if overwrite or existing.empty else pd.concat([existing, new_rows], ignore_index=True)
    combined = (
        combined.sort_values(["season", "round"])
        .drop_duplicates(["season", "round"], keep="last")
        .reset_index(drop=True)
    )
    combined.to_csv(WEATHER_FORECAST_PATH, index=False)

    return WeatherFetchSummary(
        start_season=start_season,
        end_season=end_season,
        row_count=len(combined),
        output_path=str(WEATHER_FORECAST_PATH),
    )


def _fetch_single_race_weather(race: pd.Series) -> dict[str, object]:
    event_dt = _race_datetime_utc(race)
    now = datetime.now(timezone.utc)
    if event_dt > (now + timedelta(days=15)):
        return _empty_weather_row(race)
    api_url = ARCHIVE_URL if event_dt < now else FORECAST_URL
    hourly_vars = ARCHIVE_HOURLY_VARS if event_dt < now else FORECAST_HOURLY_VARS
    params = {
        "latitude": race["lat"],
        "longitude": race["long"],
        "start_date": event_dt.date().isoformat(),
        "end_date": event_dt.date().isoformat(),
        "hourly": ",".join(hourly_vars),
        "timezone": "UTC",
    }
    try:
        payload = _get_json(api_url, params=params)
    except HTTPError:
        return _empty_weather_row(race)
    hourly = payload.get("hourly", {})
    weather_row = _nearest_hourly_row(hourly, event_dt)

    air_temp = weather_row.get("temperature_2m")
    humidity = weather_row.get("relative_humidity_2m")
    wind_speed = weather_row.get("wind_speed_10m")
    rain_probability = _extract_rain_probability(weather_row)
    weather_code = weather_row.get("weather_code")
    radiation = weather_row.get("shortwave_radiation")

    return {
        "season": int(race["season"]),
        "round": int(race["round"]),
        "forecast_air_temp": air_temp,
        "forecast_track_temp": _estimate_track_temp(air_temp=air_temp, radiation=radiation),
        "forecast_humidity": humidity,
        "forecast_wind_speed": wind_speed,
        "forecast_rain_probability": rain_probability,
        "forecast_condition": _weather_code_to_condition(weather_code, rain_probability),
    }


def _empty_weather_row(race: pd.Series) -> dict[str, object]:
    return {
        "season": int(race["season"]),
        "round": int(race["round"]),
        "forecast_air_temp": pd.NA,
        "forecast_track_temp": pd.NA,
        "forecast_humidity": pd.NA,
        "forecast_wind_speed": pd.NA,
        "forecast_rain_probability": pd.NA,
        "forecast_condition": "Unknown",
    }


def _extract_rain_probability(weather_row: dict[str, object]) -> object:
    rain_probability = weather_row.get("precipitation_probability")
    if rain_probability is not None:
        return rain_probability

    precipitation = pd.to_numeric(pd.Series([weather_row.get("precipitation")]), errors="coerce").iloc[0]
    if pd.isna(precipitation):
        return pd.NA
    if float(precipitation) <= 0:
        return 0.0
    return min(100.0, round(float(precipitation) * 100.0, 2))


def _race_datetime_utc(race: pd.Series) -> datetime:
    race_date = pd.to_datetime(race["raceDate"], utc=True)
    race_time = race.get("raceTime")
    if pd.isna(race_time):
        return race_date.to_pydatetime()
    combined = pd.to_datetime(f"{race_date.date().isoformat()}T{race_time}", utc=True)
    return combined.to_pydatetime()


def _get_json(url: str, params: dict[str, object]) -> dict:
    full_url = f"{url}?{urlencode(params)}"
    with urlopen(full_url, timeout=30) as response:
        return json.loads(response.read().decode())


def _nearest_hourly_row(hourly: dict[str, list], event_dt: datetime) -> dict[str, object]:
    times = [datetime.fromisoformat(value).replace(tzinfo=timezone.utc) for value in hourly.get("time", [])]
    if not times:
        return {}
    nearest_index = min(range(len(times)), key=lambda idx: abs((times[idx] - event_dt).total_seconds()))
    return {
        key: values[nearest_index]
        for key, values in hourly.items()
        if isinstance(values, list) and len(values) > nearest_index
    }


def _estimate_track_temp(air_temp: object, radiation: object) -> object:
    air = pd.to_numeric(pd.Series([air_temp]), errors="coerce").iloc[0]
    shortwave = pd.to_numeric(pd.Series([radiation]), errors="coerce").iloc[0]
    if pd.isna(air):
        return pd.NA
    if pd.isna(shortwave):
        return float(air + 7.0)
    return float(air + 5.0 + (shortwave / 120.0))


def _weather_code_to_condition(weather_code: object, rain_probability: object) -> str:
    code = pd.to_numeric(pd.Series([weather_code]), errors="coerce").iloc[0]
    rain = pd.to_numeric(pd.Series([rain_probability]), errors="coerce").iloc[0]
    if pd.notna(rain) and float(rain) >= 40:
        return "Rain"
    if pd.isna(code):
        return "Unknown"
    code = int(code)
    if code in {0, 1}:
        return "Clear"
    if code in {2, 3}:
        return "Cloudy"
    if code in {45, 48}:
        return "Fog"
    if code in {51, 53, 55, 56, 57, 61, 63, 65, 66, 67, 80, 81, 82}:
        return "Rain"
    if code in {71, 73, 75, 77, 85, 86}:
        return "Snow"
    if code in {95, 96, 99}:
        return "Storm"
    return "Mixed"
