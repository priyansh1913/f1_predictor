from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from fastf1.ergast import Ergast

from f1_predictor.features import build_feature_dataset, load_raw_results
from f1_predictor.model import load_model_bundle
from f1_predictor.weekend import build_target_entry_rows


@dataclass(frozen=True)
class PredictionSummary:
    stage: str
    season: int
    round_number: int
    race_name: str
    predictions: pd.DataFrame


def predict_race(season: int, round_number: int, stage: str = "final_grid") -> PredictionSummary:
    raw_results = load_raw_results()
    history = raw_results[
        (raw_results["season"] < season)
        | ((raw_results["season"] == season) & (raw_results["round"] <= round_number))
    ].copy()

    if history.empty:
        raise RuntimeError("No historical data is available for the requested prediction point.")

    feature_df, _ = build_feature_dataset(history, save_output=False)
    target_rows = feature_df[(feature_df["season"] == season) & (feature_df["round"] == round_number)].copy()

    if target_rows.empty:
        target_rows = _build_future_target_rows(
            raw_results=raw_results,
            history=history,
            season=season,
            round_number=round_number,
        )

    target_rows["position"] = pd.NA
    target_rows["status"] = pd.NA
    target_rows["isWin"] = 0

    bundle = load_model_bundle(stage=stage)

    feature_columns = bundle["numeric_columns"] + bundle["categorical_columns"]
    probabilities = bundle["pipeline"].predict_proba(target_rows[feature_columns])[:, 1]
    target_rows["win_probability"] = probabilities

    predictions = target_rows[
        ["driverName", "driverCode", "constructorName", "season", "round", "raceName", "win_probability"]
    ].copy()
    predictions.sort_values("win_probability", ascending=False, inplace=True)
    predictions.reset_index(drop=True, inplace=True)

    race_name = str(predictions.iloc[0]["raceName"]) if not predictions.empty else f"Round {round_number}"
    return PredictionSummary(
        stage=stage,
        season=season,
        round_number=round_number,
        race_name=race_name,
        predictions=predictions,
    )


def _build_future_target_rows(
    raw_results: pd.DataFrame,
    history: pd.DataFrame,
    season: int,
    round_number: int,
) -> pd.DataFrame:
    try:
        target_entries = build_target_entry_rows(raw_results=raw_results, season=season, round_number=round_number)
    except FileNotFoundError as exc:
        raise RuntimeError(
            "No weekend session data is available. Run fetch-weekend-data first so practice and qualifying can be used."
        ) from exc

    target_schedule = _get_target_race_info(season=season, round_number=round_number)
    target_entries["raceName"] = target_entries["raceName"].fillna(target_schedule["raceName"])
    target_entries["raceDate"] = target_entries["raceDate"].fillna(target_schedule["raceDate"])
    target_entries["circuitId"] = target_entries["circuitId"].fillna(target_schedule["circuitId"])
    target_entries["circuitName"] = target_entries["circuitName"].fillna(target_schedule["circuitName"])

    combined = pd.concat([history, target_entries], ignore_index=True, sort=False)
    feature_df, _ = build_feature_dataset(combined, save_output=False)
    target_rows = feature_df[(feature_df["season"] == season) & (feature_df["round"] == round_number)].copy()
    if target_rows.empty:
        raise RuntimeError(f"No entrants available for season {season}, round {round_number}.")
    return target_rows


def _get_target_race_info(season: int, round_number: int) -> dict[str, object]:
    schedule = Ergast(result_type="pandas", auto_cast=True).get_race_schedule(season=season, limit=1000)
    race_rows = schedule[schedule["round"] == round_number]
    if race_rows.empty:
        return {
            "raceName": f"Round {round_number}",
            "raceDate": pd.NaT,
            "circuitId": None,
            "circuitName": None,
        }

    race = race_rows.iloc[0]
    return {
        "raceName": race["raceName"],
        "raceDate": pd.to_datetime(race["raceDate"]),
        "circuitId": race.get("circuitId"),
        "circuitName": race.get("circuitName"),
    }
