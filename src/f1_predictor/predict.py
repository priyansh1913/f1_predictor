from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from fastf1.ergast import Ergast

from f1_predictor.features import build_feature_dataset, load_raw_results
from f1_predictor.model import SPRINT_QUALI_STAGE, load_model_bundle
from f1_predictor.weekend import build_target_entry_rows


@dataclass(frozen=True)
class PredictionSummary:
    stage: str
    season: int
    round_number: int
    race_name: str
    predictions: pd.DataFrame


@dataclass(frozen=True)
class SprintQualifyingPredictionSummary:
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

    if "final_grid_position" not in target_rows.columns:
        fallback_grid = pd.to_numeric(target_rows.get("grid_position_num", pd.Series(np.nan, index=target_rows.index)), errors="coerce")
        target_rows["final_grid_position"] = fallback_grid
    if "pit_lane_start" not in target_rows.columns:
        target_rows["pit_lane_start"] = False

    target_rows["position"] = pd.NA
    target_rows["status"] = pd.NA
    target_rows["isWin"] = 0

    bundle = load_model_bundle(stage=stage)
    feature_columns = bundle["numeric_columns"] + bundle["categorical_columns"]
    target_rows["base_win_probability"] = bundle["pipeline"].predict_proba(target_rows[feature_columns])[:, 1]

    simulation = _simulate_race_outcomes(target_rows, bundle=bundle)
    target_rows = target_rows.merge(simulation, on="driverCode", how="left")
    learned = _predict_auxiliary_probabilities(target_rows, bundle=bundle)
    target_rows = target_rows.merge(learned, on="driverCode", how="left")
    target_rows["win_probability"] = target_rows["sim_win_probability"].fillna(target_rows["base_win_probability"])
    target_rows["podium_probability"] = (
        0.65 * target_rows["podium_probability"] + 0.35 * target_rows["learned_podium_probability"].fillna(target_rows["podium_probability"])
    )
    target_rows["top_10_probability"] = (
        0.6 * target_rows["top_10_probability"] + 0.4 * target_rows["learned_top_10_probability"].fillna(target_rows["top_10_probability"])
    )
    target_rows["finish_probability"] = (
        0.55 * target_rows["finish_probability"] + 0.45 * target_rows["learned_finish_probability"].fillna(target_rows["finish_probability"])
    )
    target_rows["dnf_probability"] = 1.0 - target_rows["finish_probability"]
    target_rows["expected_finish_position"] = (
        0.7 * target_rows["expected_finish_position"] + 0.3 * target_rows["learned_finish_position"].fillna(target_rows["expected_finish_position"])
    )

    predictions = target_rows[
        [
            "driverName",
            "driverCode",
            "constructorName",
            "season",
            "round",
            "raceName",
            "win_probability",
            "podium_probability",
            "top_10_probability",
            "finish_probability",
            "dnf_probability",
            "expected_finish_position",
            "base_win_probability",
        ]
    ].copy()
    predictions.sort_values(
        ["win_probability", "podium_probability", "finish_probability"],
        ascending=False,
        inplace=True,
    )
    predictions.reset_index(drop=True, inplace=True)

    race_name = str(predictions.iloc[0]["raceName"]) if not predictions.empty else f"Round {round_number}"
    return PredictionSummary(
        stage=stage,
        season=season,
        round_number=round_number,
        race_name=race_name,
        predictions=predictions,
    )


def predict_sprint_qualifying(season: int, round_number: int) -> SprintQualifyingPredictionSummary:
    summary = predict_race(season=season, round_number=round_number, stage=SPRINT_QUALI_STAGE)
    predictions = summary.predictions[
        [
            "driverName",
            "driverCode",
            "constructorName",
            "season",
            "round",
            "raceName",
            "win_probability",
            "podium_probability",
            "top_10_probability",
            "expected_finish_position",
        ]
    ].copy()
    predictions.rename(
        columns={
            "win_probability": "pole_probability",
            "podium_probability": "top_3_probability",
            "top_10_probability": "top_10_in_sq_probability",
            "expected_finish_position": "expected_sq_position",
        },
        inplace=True,
    )
    predictions.sort_values(
        ["pole_probability", "top_3_probability", "expected_sq_position"],
        ascending=[False, False, True],
        inplace=True,
    )
    predictions.reset_index(drop=True, inplace=True)
    return SprintQualifyingPredictionSummary(
        season=season,
        round_number=round_number,
        race_name=summary.race_name,
        predictions=predictions,
    )


def _predict_auxiliary_probabilities(target_rows: pd.DataFrame, bundle: dict | None = None) -> pd.DataFrame:
    rows = target_rows.copy()
    if bundle is None:
        return pd.DataFrame(
            {
                "driverCode": rows["driverCode"],
                "learned_finish_probability": np.nan,
                "learned_podium_probability": np.nan,
                "learned_top_10_probability": np.nan,
                "learned_finish_position": np.nan,
            }
        )

    feature_columns = bundle["numeric_columns"] + bundle["categorical_columns"]
    finish_probability = (
        bundle["finish_probability_pipeline"].predict_proba(rows[feature_columns])[:, 1]
        if bundle.get("finish_probability_pipeline") is not None
        else np.full(len(rows), np.nan)
    )
    podium_probability = (
        bundle["podium_probability_pipeline"].predict_proba(rows[feature_columns])[:, 1]
        if bundle.get("podium_probability_pipeline") is not None
        else np.full(len(rows), np.nan)
    )
    top_10_probability = (
        bundle["top_10_probability_pipeline"].predict_proba(rows[feature_columns])[:, 1]
        if bundle.get("top_10_probability_pipeline") is not None
        else np.full(len(rows), np.nan)
    )
    finish_position = (
        bundle["finish_position_pipeline"].predict(rows[feature_columns])
        if bundle.get("finish_position_pipeline") is not None
        else np.full(len(rows), np.nan)
    )
    return pd.DataFrame(
        {
            "driverCode": rows["driverCode"],
            "learned_finish_probability": finish_probability,
            "learned_podium_probability": podium_probability,
            "learned_top_10_probability": top_10_probability,
            "learned_finish_position": finish_position,
        }
    )


def _simulate_race_outcomes(
    target_rows: pd.DataFrame,
    bundle: dict | None = None,
    simulations: int = 4000,
    seed: int = 42,
) -> pd.DataFrame:
    rows = target_rows.copy().reset_index(drop=True)
    if rows.empty:
        return pd.DataFrame(columns=[
            "driverCode",
            "sim_win_probability",
            "podium_probability",
            "top_10_probability",
            "finish_probability",
            "dnf_probability",
            "expected_finish_position",
        ])

    strengths = _build_strength_scores(rows, bundle=bundle)
    dnf_risk = _build_dnf_risk(rows, bundle=bundle)
    variance = _build_variance(rows)

    rng = np.random.default_rng(seed)
    n_drivers = len(rows)
    finish_positions = np.full((simulations, n_drivers), n_drivers + 1, dtype=float)
    finish_flags = np.zeros((simulations, n_drivers), dtype=bool)

    for sim in range(simulations):
        retired = rng.random(n_drivers) < dnf_risk
        perf = rng.normal(loc=strengths, scale=variance)
        perf = perf - retired * 1000.0
        order = np.argsort(-perf)
        active_order = [idx for idx in order if not retired[idx]]
        retired_order = [idx for idx in order if retired[idx]]

        pos = 1
        for idx in active_order:
            finish_positions[sim, idx] = pos
            finish_flags[sim, idx] = True
            pos += 1
        for idx in retired_order:
            finish_positions[sim, idx] = pos
            pos += 1

    win_prob = (finish_positions == 1).mean(axis=0)
    podium_prob = (finish_positions <= 3).mean(axis=0)
    top10_prob = (finish_positions <= min(10, n_drivers)).mean(axis=0)
    finish_prob = finish_flags.mean(axis=0)
    expected_finish = finish_positions.mean(axis=0)

    return pd.DataFrame(
        {
            "driverCode": rows["driverCode"],
            "sim_win_probability": win_prob,
            "podium_probability": podium_prob,
            "top_10_probability": top10_prob,
            "finish_probability": finish_prob,
            "dnf_probability": 1.0 - finish_prob,
            "expected_finish_position": expected_finish,
        }
    )


def _build_strength_scores(rows: pd.DataFrame, bundle: dict | None = None) -> np.ndarray:
    base = _series_to_float(rows.get("base_win_probability", pd.Series(0, index=rows.index)))
    strength = np.log(np.clip(base, 1e-6, 1 - 1e-6) / np.clip(1 - base, 1e-6, 1))

    strength += _rank_component(rows, "final_grid_position", weight=-0.09, fallback="qualifying_position")
    strength += _rank_component(rows, "qualifying_position", weight=-0.05)
    strength += _value_component(rows, "qualifying_gap_to_pole", weight=-1.4)
    strength += _rank_component(rows, "practice_long_run_rank", weight=-0.05)
    strength += _value_component(rows, "practice_degradation_mean", weight=-0.22)
    strength += _value_component(rows, "practice_improvement_fp1_to_fp3", weight=0.1)
    strength += _value_component(rows, "driver_finish_avg_last_5", weight=-0.08)
    strength += _value_component(rows, "team_finish_avg_last_5", weight=-0.05)
    strength += _value_component(rows, "driver_career_avg_finish", weight=-0.03)
    strength += _value_component(rows, "driver_grid_avg_last_5", weight=-0.04)

    if bundle is not None and bundle.get("finish_position_pipeline") is not None:
        feature_columns = bundle["numeric_columns"] + bundle["categorical_columns"]
        learned_finish_position = bundle["finish_position_pipeline"].predict(rows[feature_columns])
        strength += _normalized(-learned_finish_position, center=True) * 0.28
    return strength


def _build_dnf_risk(rows: pd.DataFrame, bundle: dict | None = None) -> np.ndarray:
    risk = np.full(len(rows), 0.05, dtype=float)
    risk += _value_component(rows, "driver_career_dnf_rate", weight=0.45, center=False)
    risk += _value_component(rows, "driver_career_mechanical_dnf_rate", weight=0.25, center=False)
    risk += _value_component(rows, "driver_career_incident_dnf_rate", weight=0.20, center=False)
    risk += _value_component(rows, "team_career_dnf_rate", weight=0.30, center=False)
    risk += _value_component(rows, "team_career_mechanical_dnf_rate", weight=0.20, center=False)
    risk += _value_component(rows, "driver_dnf_rate_last_5", weight=0.35, center=False)
    risk += _value_component(rows, "driver_mechanical_dnf_rate_last_5", weight=0.20, center=False)
    risk += _value_component(rows, "team_dnf_rate_last_5", weight=0.20, center=False)
    risk += _value_component(rows, "same_circuit_prev_dnf", weight=0.08, center=False)
    risk += _value_component(rows, "constructor_reliability_pressure", weight=0.12, center=False)

    missing_quali = rows.get("qualifying_position", pd.Series(pd.NA, index=rows.index)).isna().to_numpy(dtype=float)
    pit_lane = rows.get("pit_lane_start", pd.Series(False, index=rows.index)).astype(float).to_numpy()
    grid_back = (_series_to_float(rows.get("final_grid_position", pd.Series(np.nan, index=rows.index))) > 15).astype(float)
    risk += missing_quali * 0.06
    risk += pit_lane * 0.08
    risk += grid_back * 0.015

    if bundle is not None and bundle.get("finish_probability_pipeline") is not None:
        feature_columns = bundle["numeric_columns"] + bundle["categorical_columns"]
        learned_finish_probability = bundle["finish_probability_pipeline"].predict_proba(rows[feature_columns])[:, 1]
        learned_dnf = 1.0 - learned_finish_probability
        risk = 0.55 * risk + 0.45 * learned_dnf
    return np.clip(risk, 0.02, 0.65)


def _build_variance(rows: pd.DataFrame) -> np.ndarray:
    variance = np.full(len(rows), 0.9, dtype=float)
    variance += _normalized(rows.get("practice_rank_std", pd.Series(np.nan, index=rows.index)), center=False) * 0.35
    variance += _normalized(rows.get("practice_degradation_mean", pd.Series(np.nan, index=rows.index)), center=False) * 0.15
    variance += rows.get("qualifying_position", pd.Series(np.nan, index=rows.index)).isna().to_numpy(dtype=float) * 0.2
    return np.clip(variance, 0.55, 1.6)


def _rank_component(rows: pd.DataFrame, column: str, weight: float, fallback: str | None = None) -> np.ndarray:
    values = rows.get(column, pd.Series(np.nan, index=rows.index))
    if fallback is not None:
        values = _series_to_float(values).copy()
        fallback_values = _series_to_float(rows.get(fallback, pd.Series(np.nan, index=rows.index)))
        values = np.where(np.isnan(values), fallback_values, values)
        return _normalized(values, center=True) * weight
    return _normalized(values, center=True) * weight


def _value_component(rows: pd.DataFrame, column: str, weight: float, center: bool = True) -> np.ndarray:
    return _normalized(rows.get(column, pd.Series(np.nan, index=rows.index)), center=center) * weight


def _normalized(values: pd.Series | np.ndarray, center: bool = True) -> np.ndarray:
    arr = _series_to_float(values)
    if np.isnan(arr).all():
        return np.zeros_like(arr, dtype=float)
    fill_value = np.nanmedian(arr)
    arr = np.where(np.isnan(arr), fill_value, arr)
    if center:
        mean = arr.mean()
        std = arr.std()
        if std < 1e-9:
            return np.zeros_like(arr, dtype=float)
        return (arr - mean) / std
    max_abs = np.nanmax(np.abs(arr))
    if max_abs < 1e-9:
        return np.zeros_like(arr, dtype=float)
    return arr / max_abs


def _series_to_float(values: pd.Series | np.ndarray) -> np.ndarray:
    if isinstance(values, pd.Series):
        return pd.to_numeric(values, errors="coerce").to_numpy(dtype=float)
    return pd.to_numeric(pd.Series(values), errors="coerce").to_numpy(dtype=float)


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
