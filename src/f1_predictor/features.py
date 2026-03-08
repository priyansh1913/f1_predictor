from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from f1_predictor.config import FEATURES_PATH, PROCESSED_DIR, RAW_RESULTS_PATH
from f1_predictor.inputs import load_weather_forecasts
from f1_predictor.utils import ensure_dir
from f1_predictor.weekend import load_weekend_session_features


ROLLING_WINDOWS = (3, 5)


@dataclass(frozen=True)
class DatasetSummary:
    row_count: int
    trainable_row_count: int
    output_path: str


def load_raw_results() -> pd.DataFrame:
    if not RAW_RESULTS_PATH.exists():
        raise FileNotFoundError(
            f"Raw data not found at {RAW_RESULTS_PATH}. Run fetch-data first."
        )

    frame = pd.read_csv(RAW_RESULTS_PATH, parse_dates=["raceDate"])
    frame.sort_values(["season", "round", "position"], inplace=True)
    return frame


def _load_weekend_feature_frame() -> pd.DataFrame:
    try:
        raw_weekend = load_weekend_session_features()
    except FileNotFoundError:
        return pd.DataFrame()

    if raw_weekend.empty:
        return pd.DataFrame()

    join_keys = ["season", "round", "driverCode"]

    merged = None
    for session_name in ("FP1", "FP2", "FP3"):
        session_frame = raw_weekend[raw_weekend["session"] == session_name].copy()
        if session_frame.empty:
            continue

        session_frame = session_frame[
            join_keys
            + [
                "best_lap_seconds",
                "best_lap_rank",
                "lap_count",
                "best_lap_gap_to_session_best",
                "long_run_avg_lap_seconds",
                "long_run_best_stint_length",
                "long_run_degradation_per_lap",
                "primary_long_run_compound",
                "session_air_temp_mean",
                "session_track_temp_mean",
                "session_humidity_mean",
                "session_pressure_mean",
                "session_wind_speed_mean",
                "session_rainfall_flag",
            ]
        ].rename(
            columns={
                "best_lap_seconds": f"{session_name.lower()}_best_lap_seconds",
                "best_lap_rank": f"{session_name.lower()}_best_lap_rank",
                "lap_count": f"{session_name.lower()}_lap_count",
                "best_lap_gap_to_session_best": f"{session_name.lower()}_gap_to_best",
                "long_run_avg_lap_seconds": f"{session_name.lower()}_long_run_avg_lap_seconds",
                "long_run_best_stint_length": f"{session_name.lower()}_long_run_best_stint_length",
                "long_run_degradation_per_lap": f"{session_name.lower()}_long_run_degradation_per_lap",
                "primary_long_run_compound": f"{session_name.lower()}_primary_long_run_compound",
                "session_air_temp_mean": f"{session_name.lower()}_air_temp_mean",
                "session_track_temp_mean": f"{session_name.lower()}_track_temp_mean",
                "session_humidity_mean": f"{session_name.lower()}_humidity_mean",
                "session_pressure_mean": f"{session_name.lower()}_pressure_mean",
                "session_wind_speed_mean": f"{session_name.lower()}_wind_speed_mean",
                "session_rainfall_flag": f"{session_name.lower()}_rainfall_flag",
            }
        )
        merged = session_frame if merged is None else merged.merge(session_frame, on=join_keys, how="outer")

    qualifying_frame = raw_weekend[raw_weekend["session"] == "Q"].copy()
    if not qualifying_frame.empty:
        qualifying_frame = qualifying_frame[
            join_keys
            + [
                "session_position",
                "qualifying_best_lap_seconds",
                "best_lap_rank",
                "best_lap_gap_to_session_best",
                "session_air_temp_mean",
                "session_track_temp_mean",
                "session_humidity_mean",
                "session_pressure_mean",
                "session_wind_speed_mean",
                "session_rainfall_flag",
            ]
        ].rename(
            columns={
                "session_position": "qualifying_position",
                "best_lap_rank": "qualifying_lap_rank",
                "best_lap_gap_to_session_best": "qualifying_gap_to_pole",
                "session_air_temp_mean": "qualifying_air_temp_mean",
                "session_track_temp_mean": "qualifying_track_temp_mean",
                "session_humidity_mean": "qualifying_humidity_mean",
                "session_pressure_mean": "qualifying_pressure_mean",
                "session_wind_speed_mean": "qualifying_wind_speed_mean",
                "session_rainfall_flag": "qualifying_rainfall_flag",
            }
        )
        merged = qualifying_frame if merged is None else merged.merge(qualifying_frame, on=join_keys, how="outer")

    if merged is None:
        return pd.DataFrame()

    practice_rank_columns = [column for column in merged.columns if column.endswith("_best_lap_rank")]
    practice_seconds_columns = [column for column in merged.columns if column.endswith("_best_lap_seconds")]
    practice_lap_count_columns = [column for column in merged.columns if column.endswith("_lap_count")]
    practice_rank_columns = [column for column in practice_rank_columns if not column.startswith("qualifying_")]
    practice_seconds_columns = [column for column in practice_seconds_columns if not column.startswith("qualifying_")]

    merged["practice_sessions_completed"] = merged[practice_rank_columns].notna().sum(axis=1)
    merged["practice_mean_best_lap_rank"] = merged[practice_rank_columns].mean(axis=1)
    merged["practice_best_lap_seconds_min"] = merged[practice_seconds_columns].min(axis=1, skipna=True)
    merged["practice_total_lap_count"] = merged[practice_lap_count_columns].fillna(0).sum(axis=1)
    gap_columns = [column for column in merged.columns if column.endswith("_gap_to_best")]
    merged["practice_mean_gap_to_best"] = merged[gap_columns].mean(axis=1, skipna=True) if gap_columns else pd.NA
    merged["practice_best_rank"] = merged[practice_rank_columns].min(axis=1, skipna=True)
    if {"fp1_best_lap_seconds", "fp3_best_lap_seconds"}.issubset(merged.columns):
        merged["practice_improvement_fp1_to_fp3"] = (
            merged["fp1_best_lap_seconds"] - merged["fp3_best_lap_seconds"]
        )
    else:
        merged["practice_improvement_fp1_to_fp3"] = pd.NA
    temp_columns = [column for column in merged.columns if column.endswith("_air_temp_mean") and not column.startswith("qualifying_")]
    track_temp_columns = [column for column in merged.columns if column.endswith("_track_temp_mean") and not column.startswith("qualifying_")]
    rain_columns = [column for column in merged.columns if column.endswith("_rainfall_flag") and not column.startswith("qualifying_")]
    merged["practice_air_temp_mean"] = merged[temp_columns].mean(axis=1, skipna=True) if temp_columns else pd.NA
    merged["practice_track_temp_mean"] = merged[track_temp_columns].mean(axis=1, skipna=True) if track_temp_columns else pd.NA
    merged["practice_any_rain_flag"] = merged[rain_columns].fillna(0).max(axis=1) if rain_columns else 0
    return merged


def _attach_weekend_features(df: pd.DataFrame) -> pd.DataFrame:
    weekend_features = _load_weekend_feature_frame()
    if weekend_features.empty:
        return df

    return df.merge(weekend_features, on=["season", "round", "driverCode"], how="left")


def _attach_weather_forecasts(df: pd.DataFrame) -> pd.DataFrame:
    forecasts = load_weather_forecasts()
    if forecasts.empty:
        return df
    return df.merge(forecasts, on=["season", "round"], how="left")


def _add_relative_competition_features(df: pd.DataFrame) -> pd.DataFrame:
    group_keys = ["season", "round"]
    team_group_keys = ["season", "round", "constructorId"]

    if "qualifying_position" in df.columns:
        df["grid_minus_quali"] = df["grid_position_num"] - df["qualifying_position"]
        df["grid_penalty_places"] = (df["grid_minus_quali"]).clip(lower=0)
        df["grid_promotion_places"] = (-df["grid_minus_quali"]).clip(lower=0)
        df["front_row_flag"] = (df["qualifying_position"] <= 2).astype(int)
        df["top_3_quali_flag"] = (df["qualifying_position"] <= 3).astype(int)
        df["top_10_quali_flag"] = (df["qualifying_position"] <= 10).astype(int)
    else:
        df["grid_minus_quali"] = pd.NA
        df["grid_penalty_places"] = 0
        df["grid_promotion_places"] = 0
        df["front_row_flag"] = 0
        df["top_3_quali_flag"] = 0
        df["top_10_quali_flag"] = 0

    if "qualifying_gap_to_pole" in df.columns:
        df["qualifying_gap_rank"] = df.groupby(group_keys)["qualifying_gap_to_pole"].rank(method="min")
    else:
        df["qualifying_gap_rank"] = pd.NA

    practice_rank_cols = [column for column in ("fp1_best_lap_rank", "fp2_best_lap_rank", "fp3_best_lap_rank") if column in df.columns]
    if practice_rank_cols:
        df["practice_rank_std"] = df[practice_rank_cols].std(axis=1)
    else:
        df["practice_rank_std"] = pd.NA

    long_run_cols = [
        column for column in ("fp1_long_run_avg_lap_seconds", "fp2_long_run_avg_lap_seconds", "fp3_long_run_avg_lap_seconds")
        if column in df.columns
    ]
    degradation_cols = [
        column for column in ("fp1_long_run_degradation_per_lap", "fp2_long_run_degradation_per_lap", "fp3_long_run_degradation_per_lap")
        if column in df.columns
    ]
    if long_run_cols:
        df["practice_long_run_avg_seconds"] = df[long_run_cols].mean(axis=1, skipna=True)
        df["practice_long_run_best_seconds"] = df[long_run_cols].min(axis=1, skipna=True)
        df["practice_long_run_rank"] = df.groupby(group_keys)["practice_long_run_best_seconds"].rank(method="min")
    else:
        df["practice_long_run_avg_seconds"] = pd.NA
        df["practice_long_run_best_seconds"] = pd.NA
        df["practice_long_run_rank"] = pd.NA
    if degradation_cols:
        df["practice_degradation_mean"] = df[degradation_cols].mean(axis=1, skipna=True)
    else:
        df["practice_degradation_mean"] = pd.NA

    for column in (
        "qualifying_position",
        "qualifying_gap_to_pole",
        "practice_mean_best_lap_rank",
        "practice_mean_gap_to_best",
        "practice_best_rank",
        "practice_long_run_rank",
        "practice_degradation_mean",
    ):
        if column not in df.columns:
            continue
        df[f"{column}_field_delta"] = df[column] - df.groupby(group_keys)[column].transform("median")
        df[f"{column}_team_delta"] = df[column] - df.groupby(team_group_keys)[column].transform("median")

    df["constructor_driver_count"] = df.groupby(team_group_keys)["driverId"].transform("count")
    return df


def _rolling_mean(series: pd.Series, window: int) -> pd.Series:
    return series.shift(1).rolling(window=window, min_periods=1).mean()


def _rolling_sum(series: pd.Series, window: int) -> pd.Series:
    return series.shift(1).rolling(window=window, min_periods=1).sum()


def build_feature_dataset(
    raw_results: pd.DataFrame | None = None, save_output: bool = True
) -> tuple[pd.DataFrame, DatasetSummary]:
    df = raw_results.copy() if raw_results is not None else load_raw_results()
    df = _attach_weekend_features(df)
    df = _attach_weather_forecasts(df)
    df.sort_values(["season", "round", "raceDate", "driverId"], inplace=True)
    df["finish_position_num"] = pd.to_numeric(df["position"], errors="coerce")
    df["grid_position_num"] = pd.to_numeric(df["grid"], errors="coerce")
    df["did_finish"] = (~df["status"].fillna("").str.contains("Not classified|Did not", case=False)).astype(int)
    df["dnf_flag"] = (df["did_finish"] == 0).astype(int)
    status_text = df["status"].fillna("").str.lower()
    mechanical_keywords = "engine|gearbox|power unit|hydraulic|transmission|brake|cooling|electrical|fuel|oil|driveshaft|turbo|ers|clutch|mechanical|water leak|battery|exhaust|differential|suspension"
    incident_keywords = "accident|collision|spun off|damage|puncture|contact|crash"
    df["mechanical_dnf_flag"] = ((df["dnf_flag"] == 1) & status_text.str.contains(mechanical_keywords, regex=True)).astype(int)
    df["incident_dnf_flag"] = ((df["dnf_flag"] == 1) & status_text.str.contains(incident_keywords, regex=True)).astype(int)
    df["finish_streak_before"] = (
        df.groupby("driverId", group_keys=False)["did_finish"]
        .transform(lambda series: series.shift(1).fillna(1).groupby((series.shift(1).fillna(1) == 0).cumsum()).cumsum())
    )

    driver_groups = df.groupby("driverId", group_keys=False)
    team_groups = df.groupby("constructorId", group_keys=False)
    season_driver_groups = df.groupby(["season", "driverId"], group_keys=False)
    season_team_groups = df.groupby(["season", "constructorId"], group_keys=False)

    df["career_starts_before"] = driver_groups.cumcount()
    df["season_starts_before"] = season_driver_groups.cumcount()
    df["driver_career_avg_finish"] = driver_groups["finish_position_num"].transform(
        lambda series: series.shift(1).expanding(min_periods=1).mean()
    )
    df["driver_career_avg_grid"] = driver_groups["grid_position_num"].transform(
        lambda series: series.shift(1).expanding(min_periods=1).mean()
    )
    df["driver_career_points_avg"] = driver_groups["points"].transform(
        lambda series: series.shift(1).expanding(min_periods=1).mean()
    )
    df["driver_career_win_rate"] = driver_groups["isWin"].transform(
        lambda series: series.shift(1).expanding(min_periods=1).mean()
    )
    df["driver_career_dnf_rate"] = driver_groups["dnf_flag"].transform(
        lambda series: series.shift(1).expanding(min_periods=1).mean()
    )
    df["driver_career_mechanical_dnf_rate"] = driver_groups["mechanical_dnf_flag"].transform(
        lambda series: series.shift(1).expanding(min_periods=1).mean()
    )
    df["driver_career_incident_dnf_rate"] = driver_groups["incident_dnf_flag"].transform(
        lambda series: series.shift(1).expanding(min_periods=1).mean()
    )
    df["season_points_before"] = season_driver_groups["points"].cumsum() - df["points"]
    df["season_wins_before"] = season_driver_groups["isWin"].cumsum() - df["isWin"]
    df["team_season_points_before"] = season_team_groups["points"].cumsum() - df["points"]
    df["team_season_wins_before"] = season_team_groups["isWin"].cumsum() - df["isWin"]
    df["team_career_avg_finish"] = team_groups["finish_position_num"].transform(
        lambda series: series.shift(1).expanding(min_periods=1).mean()
    )
    df["team_career_points_avg"] = team_groups["points"].transform(
        lambda series: series.shift(1).expanding(min_periods=1).mean()
    )
    df["team_career_dnf_rate"] = team_groups["dnf_flag"].transform(
        lambda series: series.shift(1).expanding(min_periods=1).mean()
    )
    df["team_career_mechanical_dnf_rate"] = team_groups["mechanical_dnf_flag"].transform(
        lambda series: series.shift(1).expanding(min_periods=1).mean()
    )
    df["constructor_reliability_pressure"] = df["team_career_mechanical_dnf_rate"] - df["driver_career_mechanical_dnf_rate"]

    for window in ROLLING_WINDOWS:
        df[f"driver_finish_avg_last_{window}"] = driver_groups["finish_position_num"].transform(
            lambda series, current_window=window: _rolling_mean(series, current_window)
        )
        df[f"driver_grid_avg_last_{window}"] = driver_groups["grid_position_num"].transform(
            lambda series, current_window=window: _rolling_mean(series, current_window)
        )
        df[f"driver_points_sum_last_{window}"] = driver_groups["points"].transform(
            lambda series, current_window=window: _rolling_sum(series, current_window)
        )
        df[f"driver_win_rate_last_{window}"] = driver_groups["isWin"].transform(
            lambda series, current_window=window: _rolling_mean(series, current_window)
        )
        df[f"driver_dnf_rate_last_{window}"] = driver_groups["dnf_flag"].transform(
            lambda series, current_window=window: _rolling_mean(series, current_window)
        )
        df[f"driver_mechanical_dnf_rate_last_{window}"] = driver_groups["mechanical_dnf_flag"].transform(
            lambda series, current_window=window: _rolling_mean(series, current_window)
        )
        df[f"team_points_sum_last_{window}"] = team_groups["points"].transform(
            lambda series, current_window=window: _rolling_sum(series, current_window)
        )
        df[f"team_finish_avg_last_{window}"] = team_groups["finish_position_num"].transform(
            lambda series, current_window=window: _rolling_mean(series, current_window)
        )
        df[f"team_dnf_rate_last_{window}"] = team_groups["dnf_flag"].transform(
            lambda series, current_window=window: _rolling_mean(series, current_window)
        )
        df[f"team_mechanical_dnf_rate_last_{window}"] = team_groups["mechanical_dnf_flag"].transform(
            lambda series, current_window=window: _rolling_mean(series, current_window)
        )

    df["same_circuit_prev_finish"] = (
        df.groupby(["driverId", "circuitId"], group_keys=False)["finish_position_num"]
        .transform(lambda series: series.shift(1))
    )
    df["same_circuit_prev_grid"] = (
        df.groupby(["driverId", "circuitId"], group_keys=False)["grid_position_num"]
        .transform(lambda series: series.shift(1))
    )
    df["same_circuit_prev_dnf"] = (
        df.groupby(["driverId", "circuitId"], group_keys=False)["dnf_flag"].transform(lambda series: series.shift(1))
    )

    df = _add_relative_competition_features(df)

    fill_zero_columns = [column for column in df.columns if column.endswith("_before") or "sum_last" in column]
    fill_zero_columns += ["career_starts_before", "season_starts_before"]
    fill_median_columns = [
        column
        for column in df.columns
        if column.startswith("driver_")
        or column.startswith("team_")
        or column.startswith("same_circuit_")
        or column.startswith("fp")
        or column.startswith("practice_")
        or column.startswith("qualifying_")
        or column.startswith("forecast_")
    ]
    fill_median_columns = [column for column in fill_median_columns if column not in fill_zero_columns]

    for column in sorted(set(fill_zero_columns)):
        df[column] = df[column].fillna(0)
    for column in sorted(set(fill_median_columns)):
        df[column] = df[column].fillna(df[column].median())

    if save_output:
        ensure_dir(PROCESSED_DIR)
        df.to_csv(FEATURES_PATH, index=False)

    trainable_rows = int((df["career_starts_before"] > 0).sum())
    summary = DatasetSummary(
        row_count=len(df),
        trainable_row_count=trainable_rows,
        output_path=str(FEATURES_PATH if save_output else "<in-memory>"),
    )
    return df, summary
