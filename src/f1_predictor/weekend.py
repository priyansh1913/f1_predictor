from __future__ import annotations

from dataclasses import dataclass
import re
import time
from typing import Iterable

import pandas as pd
import fastf1
import numpy as np
from fastf1.ergast import Ergast
from fastf1.req import RateLimitExceededError

from f1_predictor.config import GRID_PENALTIES_PATH, RAW_DIR, RAW_WEEKEND_FEATURES_PATH
from f1_predictor.inputs import load_season_lineups
from f1_predictor.utils import ensure_dir


SESSION_IDENTIFIERS = ("FP1", "FP2", "FP3", "SQ", "S", "Q")


@dataclass(frozen=True)
class WeekendFetchSummary:
    start_season: int
    end_season: int
    row_count: int
    output_path: str


def _slugify(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")


def load_weekend_session_features() -> pd.DataFrame:
    if not RAW_WEEKEND_FEATURES_PATH.exists():
        raise FileNotFoundError(
            f"Weekend feature data not found at {RAW_WEEKEND_FEATURES_PATH}. Run fetch-weekend-data first."
        )

    return pd.read_csv(RAW_WEEKEND_FEATURES_PATH, parse_dates=["raceDate"])


def load_grid_penalties() -> pd.DataFrame:
    if not GRID_PENALTIES_PATH.exists():
        return pd.DataFrame(
            columns=[
                "season",
                "round",
                "driverCode",
                "grid_penalty_places",
                "final_grid_position",
                "pit_lane_start",
                "penalty_reason",
            ]
        )

    penalties = pd.read_csv(GRID_PENALTIES_PATH)
    expected = [
        "season",
        "round",
        "driverCode",
        "grid_penalty_places",
        "final_grid_position",
        "pit_lane_start",
        "penalty_reason",
    ]
    for column in expected:
        if column not in penalties.columns:
            penalties[column] = pd.NA
    penalties["grid_penalty_places"] = pd.to_numeric(penalties["grid_penalty_places"], errors="coerce").fillna(0)
    penalties["final_grid_position"] = pd.to_numeric(penalties["final_grid_position"], errors="coerce")
    penalties["pit_lane_start"] = penalties["pit_lane_start"].astype("boolean").fillna(False)
    penalties["driverCode"] = penalties["driverCode"].fillna("").astype(str)
    return penalties[expected]


def validate_weekend_dataset() -> pd.DataFrame:
    weekend = _load_existing_weekend_features()
    if weekend.empty:
        return pd.DataFrame(columns=["season", "round", "sessions_found", "is_complete"])

    validation = (
        weekend.groupby(["season", "round"], as_index=False)["session"]
        .nunique()
        .rename(columns={"session": "sessions_found"})
    )
    session_sets = weekend.groupby(["season", "round"])["session"].agg(lambda values: set(values.tolist()))
    validation["is_complete"] = validation.apply(
        lambda row: _is_complete_session_set(session_sets.get((row["season"], row["round"]), set())),
        axis=1,
    )
    return validation.sort_values(["season", "round"]).reset_index(drop=True)


def _load_existing_weekend_features() -> pd.DataFrame:
    if not RAW_WEEKEND_FEATURES_PATH.exists():
        return pd.DataFrame()
    return pd.read_csv(RAW_WEEKEND_FEATURES_PATH, parse_dates=["raceDate"])


def _completed_race_keys(frame: pd.DataFrame) -> set[tuple[int, int]]:
    if frame.empty or "season" not in frame.columns or "round" not in frame.columns:
        return set()
    session_sets = frame.groupby(["season", "round"])["session"].agg(lambda values: set(values.tolist()))
    return {
        (int(season), int(round_number))
        for (season, round_number), sessions in session_sets.items()
        if _is_complete_session_set(sessions)
    }


def _is_complete_session_set(sessions: set[str]) -> bool:
    standard_weekend = {"FP1", "FP2", "FP3", "Q"}
    sprint_weekend = {"FP1", "SQ", "S", "Q"}
    return standard_weekend.issubset(sessions) or sprint_weekend.issubset(sessions)


def _save_weekend_frames(frames: list[pd.DataFrame]) -> pd.DataFrame:
    combined = pd.concat(frames, ignore_index=True)
    combined.sort_values(["season", "round", "session", "session_position", "driverCode"], inplace=True)
    ensure_dir(RAW_DIR)
    combined.to_csv(RAW_WEEKEND_FEATURES_PATH, index=False)
    return combined


def _get_schedule_with_retry(ergast: Ergast, season: int) -> pd.DataFrame:
    for attempt in range(3):
        try:
            return ergast.get_race_schedule(season=season, limit=1000)
        except RateLimitExceededError:
            if attempt == 2:
                raise
            time.sleep(30 * (attempt + 1))
    return pd.DataFrame()


def fetch_weekend_session_features(start_season: int, end_season: int) -> WeekendFetchSummary:
    return fetch_weekend_session_features_range(
        start_season=start_season,
        end_season=end_season,
        round_number=None,
    )


def fetch_weekend_session_features_range(
    start_season: int,
    end_season: int,
    round_number: int | None = None,
) -> WeekendFetchSummary:
    if start_season > end_season:
        raise ValueError("start_season must be less than or equal to end_season")

    ergast = Ergast(result_type="pandas", auto_cast=True)
    existing = _load_existing_weekend_features()
    completed_races = _completed_race_keys(existing)
    frames: list[pd.DataFrame] = [existing] if not existing.empty else []

    for season in range(start_season, end_season + 1):
        schedule = _get_schedule_with_retry(ergast=ergast, season=season)
        if schedule.empty:
            continue
        if round_number is not None:
            schedule = schedule[schedule["round"] == round_number].copy()
            if schedule.empty:
                continue

        for _, race_info in schedule.sort_values("round").iterrows():
            race_key = (season, int(race_info["round"]))
            if race_key in completed_races:
                continue

            race_frames = list(
                _race_session_frames(
                    season=season,
                    round_number=race_key[1],
                    race_name=str(race_info["raceName"]),
                    race_date=pd.to_datetime(race_info["raceDate"]),
                    circuit_id=race_info.get("circuitId"),
                    circuit_name=race_info.get("circuitName"),
                )
            )
            if not race_frames:
                continue

            frames.append(pd.concat(race_frames, ignore_index=True))
            completed_races.add(race_key)
            _save_weekend_frames(frames)

    if not frames:
        raise RuntimeError("No weekend session data was returned by FastF1.")

    combined = _save_weekend_frames(frames)

    return WeekendFetchSummary(
        start_season=start_season,
        end_season=end_season,
        row_count=len(combined),
        output_path=str(RAW_WEEKEND_FEATURES_PATH),
    )


def build_target_entry_rows(
    raw_results: pd.DataFrame,
    season: int,
    round_number: int,
    weekend_session_features: pd.DataFrame | None = None,
) -> pd.DataFrame:
    weekend_df = weekend_session_features.copy() if weekend_session_features is not None else load_weekend_session_features()
    target_sessions = weekend_df[
        (weekend_df["season"] == season) & (weekend_df["round"] == round_number)
    ].copy()

    if target_sessions.empty:
        raise RuntimeError(
            f"No weekend session data found for season {season}, round {round_number}. "
            "Run fetch-weekend-data for that season first."
        )

    preference = pd.Categorical(target_sessions["session"], categories=["Q", "SQ", "FP3", "FP2", "FP1", "S"], ordered=True)
    target_sessions = target_sessions.assign(_session_preference=preference)
    target_sessions.sort_values(["driverCode", "_session_preference"], inplace=True)
    entrants = target_sessions.groupby("driverCode", dropna=False, as_index=False).first()

    latest_driver_rows = (
        raw_results.sort_values(["season", "round", "raceDate"])
        .dropna(subset=["driverCode"])
        .groupby("driverCode", as_index=False)
        .tail(1)
    )
    latest_team_rows = (
        raw_results.sort_values(["season", "round", "raceDate"])
        .dropna(subset=["constructorName"])
        .groupby("constructorName", as_index=False)
        .tail(1)
    )

    entrants = entrants.merge(
        latest_driver_rows[
            ["driverCode", "driverId", "givenName", "familyName", "driverName", "constructorId"]
        ],
        on="driverCode",
        how="left",
        suffixes=("", "_history"),
    )
    entrants = entrants.merge(
        latest_team_rows[["constructorName", "constructorId"]],
        on="constructorName",
        how="left",
        suffixes=("", "_team"),
    )
    lineup_rows = load_season_lineups()
    if not lineup_rows.empty:
        season_lineup = lineup_rows[lineup_rows["season"] == season].copy()
        if not season_lineup.empty:
            entrants = entrants.merge(
                season_lineup[
                    [
                        "driverCode",
                        "driverId",
                        "givenName",
                        "familyName",
                        "driverName",
                        "constructorId",
                        "constructorName",
                    ]
                ],
                on="driverCode",
                how="left",
                suffixes=("", "_lineup"),
            )
            for column in ("driverId", "givenName", "familyName", "driverName", "constructorId", "constructorName"):
                lineup_column = f"{column}_lineup"
                if lineup_column in entrants.columns:
                    entrants[column] = entrants[lineup_column].combine_first(entrants[column])

    entrants["driverName"] = entrants["driverName"].fillna(
        entrants["givenName"].fillna("").str.strip() + " " + entrants["familyName"].fillna("").str.strip()
    ).str.strip()
    entrants["driverId"] = entrants["driverId"].fillna(entrants["driverName"].map(_slugify))
    entrants["constructorId"] = entrants["constructorId"].fillna(entrants["constructorId_team"])
    entrants["grid"] = entrants["session_position"].where(entrants["session"].isin(["Q", "SQ"]))
    entrants = _apply_grid_penalties(entrants, season=season, round_number=round_number)
    entrants = _filter_confirmed_starters(entrants)

    target_rows = pd.DataFrame(
        {
            "season": season,
            "round": round_number,
            "raceName": entrants["raceName"],
            "raceDate": entrants["raceDate"],
            "circuitId": entrants["circuitId"],
            "circuitName": entrants["circuitName"],
            "driverId": entrants["driverId"],
            "driverCode": entrants["driverCode"].fillna(""),
            "givenName": entrants["givenName"],
            "familyName": entrants["familyName"],
            "driverName": entrants["driverName"],
            "constructorId": entrants["constructorId"],
            "constructorName": entrants["constructorName"],
            "position": pd.NA,
            "grid": entrants["grid"],
            "points": 0.0,
            "status": pd.NA,
            "isWin": 0,
        }
    )
    return target_rows


def _filter_confirmed_starters(entrants: pd.DataFrame) -> pd.DataFrame:
    if entrants.empty:
        return entrants
    has_final_grid = "final_grid_position" in entrants.columns and entrants["final_grid_position"].notna().any()
    has_pit_lane = "pit_lane_start" in entrants.columns and entrants["pit_lane_start"].fillna(False).any()
    if not has_final_grid and not has_pit_lane:
        return entrants

    starter_mask = pd.Series(False, index=entrants.index)
    if has_final_grid:
        starter_mask = starter_mask | entrants["final_grid_position"].notna()
    if has_pit_lane:
        starter_mask = starter_mask | entrants["pit_lane_start"].fillna(False).astype(bool)

    filtered = entrants.loc[starter_mask].copy()
    if filtered.empty:
        return entrants
    if "final_grid_position" in filtered.columns:
        filtered.sort_values(["final_grid_position", "grid", "driverCode"], na_position="last", inplace=True)
    return filtered.reset_index(drop=True)


def _race_session_frames(
    season: int,
    round_number: int,
    race_name: str,
    race_date: pd.Timestamp,
    circuit_id: object,
    circuit_name: object,
) -> Iterable[pd.DataFrame]:
    for session_identifier in SESSION_IDENTIFIERS:
        try:
            session = fastf1.get_session(season, round_number, session_identifier)
            session.load(
                telemetry=False,
                weather=True,
                messages=session_identifier in {"SQ", "Q"},
            )
            frame = _extract_session_frame(
                session=session,
                season=season,
                round_number=round_number,
                race_name=race_name,
                race_date=race_date,
                circuit_id=circuit_id,
                circuit_name=circuit_name,
                session_identifier=session_identifier,
            )
            if not frame.empty:
                yield frame
        except Exception:
            continue


def _extract_session_frame(
    session,
    season: int,
    round_number: int,
    race_name: str,
    race_date: pd.Timestamp,
    circuit_id: object,
    circuit_name: object,
    session_identifier: str,
) -> pd.DataFrame:
    results = session.results.copy()
    if results.empty:
        return pd.DataFrame()

    rename_map = {
        "Abbreviation": "driverCode",
        "FullName": "driverName",
        "FirstName": "givenName",
        "LastName": "familyName",
        "TeamId": "constructorId",
        "TeamName": "constructorName",
        "DriverNumber": "driverNumber",
        "Position": "session_position",
        "Q1": "q1_time",
        "Q2": "q2_time",
        "Q3": "q3_time",
    }
    keep_columns = [column for column in rename_map if column in results.columns]
    base = results[keep_columns].rename(columns={column: rename_map[column] for column in keep_columns}).copy()

    lap_summary = _extract_lap_summary(session)
    if not lap_summary.empty:
        base = base.merge(lap_summary, on="driverNumber", how="left")
    else:
        base["best_lap_seconds"] = pd.NA
        base["best_lap_rank"] = pd.NA
        base["lap_count"] = 0

    long_run_summary = _extract_long_run_summary(session)
    if not long_run_summary.empty:
        base = base.merge(long_run_summary, on="driverNumber", how="left")
    else:
        base["long_run_avg_lap_seconds"] = pd.NA
        base["long_run_best_stint_length"] = pd.NA
        base["long_run_degradation_per_lap"] = pd.NA
        base["primary_long_run_compound"] = pd.NA
        base["long_run_soft_avg_lap_seconds"] = pd.NA
        base["long_run_medium_avg_lap_seconds"] = pd.NA
        base["long_run_hard_avg_lap_seconds"] = pd.NA
        base["long_run_soft_best_stint_length"] = pd.NA
        base["long_run_medium_best_stint_length"] = pd.NA
        base["long_run_hard_best_stint_length"] = pd.NA

    if session_identifier in {"Q", "SQ"}:
        q_columns = [column for column in ("q1_time", "q2_time", "q3_time") if column in base.columns]
        if q_columns:
            q_seconds = base[q_columns].apply(pd.to_timedelta).apply(lambda series: series.dt.total_seconds())
            base["qualifying_best_lap_seconds"] = q_seconds.min(axis=1, skipna=True)
        else:
            base["qualifying_best_lap_seconds"] = base["best_lap_seconds"]
    else:
        base["qualifying_best_lap_seconds"] = pd.NA

    if "best_lap_seconds" in base.columns:
        best_session_time = base["best_lap_seconds"].min(skipna=True)
        if pd.notna(best_session_time):
            base["best_lap_gap_to_session_best"] = base["best_lap_seconds"] - best_session_time
        else:
            base["best_lap_gap_to_session_best"] = pd.NA
    else:
        base["best_lap_gap_to_session_best"] = pd.NA

    weather_summary = _extract_weather_summary(session)
    for column, value in weather_summary.items():
        base[column] = value

    base["season"] = season
    base["round"] = round_number
    base["raceName"] = race_name
    base["raceDate"] = race_date
    base["circuitId"] = circuit_id
    base["circuitName"] = circuit_name
    base["session"] = session_identifier
    return base


def _extract_lap_summary(session) -> pd.DataFrame:
    laps = session.laps.copy()
    if laps.empty or "LapTime" not in laps.columns:
        return pd.DataFrame(columns=["driverNumber", "best_lap_seconds", "best_lap_rank", "lap_count"])

    candidate_laps = laps[["DriverNumber", "LapTime"]].copy()
    if "Deleted" in laps.columns:
        deleted_mask = laps["Deleted"].astype("boolean").fillna(False)
        candidate_laps = candidate_laps[~deleted_mask]
    candidate_laps = candidate_laps.dropna(subset=["LapTime"])
    if candidate_laps.empty:
        return pd.DataFrame(columns=["driverNumber", "best_lap_seconds", "best_lap_rank", "lap_count"])

    summary = candidate_laps.groupby("DriverNumber", as_index=False).agg(
        best_lap=("LapTime", "min"),
        lap_count=("LapTime", "count"),
    )
    summary["best_lap_seconds"] = summary["best_lap"].dt.total_seconds()
    summary["best_lap_rank"] = summary["best_lap_seconds"].rank(method="min")
    summary.rename(columns={"DriverNumber": "driverNumber"}, inplace=True)
    return summary[["driverNumber", "best_lap_seconds", "best_lap_rank", "lap_count"]]


def _extract_weather_summary(session) -> dict[str, object]:
    weather = session.weather_data.copy()
    if weather.empty:
        return {
            "session_air_temp_mean": pd.NA,
            "session_track_temp_mean": pd.NA,
            "session_humidity_mean": pd.NA,
            "session_pressure_mean": pd.NA,
            "session_wind_speed_mean": pd.NA,
            "session_rainfall_flag": 0,
        }

    summary = {}
    for source, target in (
        ("AirTemp", "session_air_temp_mean"),
        ("TrackTemp", "session_track_temp_mean"),
        ("Humidity", "session_humidity_mean"),
        ("Pressure", "session_pressure_mean"),
        ("WindSpeed", "session_wind_speed_mean"),
    ):
        summary[target] = pd.to_numeric(weather.get(source), errors="coerce").mean()

    rainfall_series = weather.get("Rainfall")
    if rainfall_series is None:
        summary["session_rainfall_flag"] = 0
    else:
        rainfall_numeric = pd.to_numeric(rainfall_series, errors="coerce")
        if rainfall_numeric.notna().any():
            summary["session_rainfall_flag"] = int((rainfall_numeric.fillna(0) > 0).any())
        else:
            rainfall_text = rainfall_series.astype(str).str.lower()
            summary["session_rainfall_flag"] = int(rainfall_text.isin(["true", "1", "yes"]).any())
    return summary


def _extract_long_run_summary(session) -> pd.DataFrame:
    laps = session.laps.copy()
    required_columns = {"DriverNumber", "LapTime", "Stint", "Compound", "LapNumber"}
    if laps.empty or not required_columns.issubset(laps.columns):
        return pd.DataFrame(
            columns=[
                "driverNumber",
                "long_run_avg_lap_seconds",
                "long_run_best_stint_length",
                "long_run_degradation_per_lap",
                "primary_long_run_compound",
                "long_run_soft_avg_lap_seconds",
                "long_run_medium_avg_lap_seconds",
                "long_run_hard_avg_lap_seconds",
                "long_run_soft_best_stint_length",
                "long_run_medium_best_stint_length",
                "long_run_hard_best_stint_length",
            ]
        )

    candidate_laps = laps.copy()
    if "Deleted" in candidate_laps.columns:
        deleted_mask = candidate_laps["Deleted"].astype("boolean").fillna(False)
        candidate_laps = candidate_laps[~deleted_mask]
    if "PitOutTime" in candidate_laps.columns:
        candidate_laps = candidate_laps[candidate_laps["PitOutTime"].isna()]
    if "PitInTime" in candidate_laps.columns:
        candidate_laps = candidate_laps[candidate_laps["PitInTime"].isna()]
    candidate_laps = candidate_laps.dropna(subset=["LapTime", "Stint", "Compound", "LapNumber"])
    if candidate_laps.empty:
        return pd.DataFrame(
            columns=[
                "driverNumber",
                "long_run_avg_lap_seconds",
                "long_run_best_stint_length",
                "long_run_degradation_per_lap",
                "primary_long_run_compound",
                "long_run_soft_avg_lap_seconds",
                "long_run_medium_avg_lap_seconds",
                "long_run_hard_avg_lap_seconds",
                "long_run_soft_best_stint_length",
                "long_run_medium_best_stint_length",
                "long_run_hard_best_stint_length",
            ]
        )

    candidate_laps["lap_seconds"] = candidate_laps["LapTime"].dt.total_seconds()
    candidate_laps["Compound"] = candidate_laps["Compound"].astype(str)

    rows = []
    for (driver_number, stint), group in candidate_laps.groupby(["DriverNumber", "Stint"]):
        group = group.sort_values("LapNumber").copy()
        if len(group) < 5:
            continue
        x = np.arange(len(group), dtype=float)
        y = group["lap_seconds"].to_numpy(dtype=float)
        slope = float(np.polyfit(x, y, 1)[0]) if len(group) >= 2 else float("nan")
        rows.append(
            {
                "driverNumber": driver_number,
                "stint": int(stint),
                "stint_length": len(group),
                "compound": group["Compound"].mode().iloc[0] if not group["Compound"].mode().empty else group["Compound"].iloc[0],
                "stint_avg_lap_seconds": float(group["lap_seconds"].mean()),
                "stint_degradation_per_lap": slope,
            }
        )

    if not rows:
        return pd.DataFrame(
            columns=[
                "driverNumber",
                "long_run_avg_lap_seconds",
                "long_run_best_stint_length",
                "long_run_degradation_per_lap",
                "primary_long_run_compound",
                "long_run_soft_avg_lap_seconds",
                "long_run_medium_avg_lap_seconds",
                "long_run_hard_avg_lap_seconds",
                "long_run_soft_best_stint_length",
                "long_run_medium_best_stint_length",
                "long_run_hard_best_stint_length",
            ]
        )

    summary = pd.DataFrame(rows)
    summary.sort_values(["driverNumber", "stint_length", "stint_avg_lap_seconds"], ascending=[True, False, True], inplace=True)
    best_stints = summary.groupby("driverNumber", as_index=False).first()
    compound_summary = (
        summary[summary["compound"].isin(["SOFT", "MEDIUM", "HARD"])].copy()
        .sort_values(["driverNumber", "compound", "stint_length", "stint_avg_lap_seconds"], ascending=[True, True, False, True])
        .groupby(["driverNumber", "compound"], as_index=False)
        .first()
    )
    if not compound_summary.empty:
        compound_summary["compound"] = compound_summary["compound"].str.lower()
        avg_pivot = compound_summary.pivot(index="driverNumber", columns="compound", values="stint_avg_lap_seconds")
        len_pivot = compound_summary.pivot(index="driverNumber", columns="compound", values="stint_length")
        avg_pivot = avg_pivot.rename(columns={compound: f"long_run_{compound}_avg_lap_seconds" for compound in avg_pivot.columns})
        len_pivot = len_pivot.rename(columns={compound: f"long_run_{compound}_best_stint_length" for compound in len_pivot.columns})
        compound_features = avg_pivot.join(len_pivot, how="outer").reset_index()
        best_stints = best_stints.merge(compound_features, on="driverNumber", how="left")
    best_stints.rename(
        columns={
            "stint_avg_lap_seconds": "long_run_avg_lap_seconds",
            "stint_length": "long_run_best_stint_length",
            "stint_degradation_per_lap": "long_run_degradation_per_lap",
            "compound": "primary_long_run_compound",
        },
        inplace=True,
    )
    for column in [
        "long_run_soft_avg_lap_seconds",
        "long_run_medium_avg_lap_seconds",
        "long_run_hard_avg_lap_seconds",
        "long_run_soft_best_stint_length",
        "long_run_medium_best_stint_length",
        "long_run_hard_best_stint_length",
    ]:
        if column not in best_stints.columns:
            best_stints[column] = pd.NA
    return best_stints[
        [
            "driverNumber",
            "long_run_avg_lap_seconds",
            "long_run_best_stint_length",
            "long_run_degradation_per_lap",
            "primary_long_run_compound",
            "long_run_soft_avg_lap_seconds",
            "long_run_medium_avg_lap_seconds",
            "long_run_hard_avg_lap_seconds",
            "long_run_soft_best_stint_length",
            "long_run_medium_best_stint_length",
            "long_run_hard_best_stint_length",
        ]
    ]


def _apply_grid_penalties(entrants: pd.DataFrame, season: int, round_number: int) -> pd.DataFrame:
    penalties = load_grid_penalties()
    if penalties.empty:
        entrants["grid_penalty_places"] = 0.0
        entrants["penalty_reason"] = pd.NA
        return entrants

    race_penalties = penalties[(penalties["season"] == season) & (penalties["round"] == round_number)].copy()
    if race_penalties.empty:
        entrants["grid_penalty_places"] = 0.0
        entrants["penalty_reason"] = pd.NA
        return entrants

    entrants = entrants.merge(
        race_penalties[
            ["driverCode", "grid_penalty_places", "final_grid_position", "pit_lane_start", "penalty_reason"]
        ],
        on="driverCode",
        how="left",
    )
    entrants["grid_penalty_places"] = pd.to_numeric(entrants["grid_penalty_places"], errors="coerce").fillna(0)
    entrants["grid"] = entrants["grid"] + entrants["grid_penalty_places"]
    entrants["pit_lane_start"] = entrants["pit_lane_start"].astype("boolean").fillna(False)
    entrants.loc[entrants["final_grid_position"].notna(), "grid"] = entrants.loc[
        entrants["final_grid_position"].notna(), "final_grid_position"
    ]
    entrants.loc[entrants["pit_lane_start"], "grid"] = entrants["grid"].max(skipna=True) + 1
    return entrants
