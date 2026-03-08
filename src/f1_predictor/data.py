from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Iterable

import pandas as pd
from fastf1.ergast import Ergast
from fastf1.exceptions import ErgastInvalidRequestError

from f1_predictor.config import RAW_RESULTS_PATH, RAW_DIR
from f1_predictor.utils import ensure_dir


ERGAST_RESULT_COLUMNS = [
    "position",
    "grid",
    "points",
    "status",
    "driverId",
    "driverCode",
    "givenName",
    "familyName",
    "constructorId",
    "constructorName",
]


@dataclass(frozen=True)
class FetchSummary:
    start_season: int
    end_season: int
    row_count: int
    output_path: str


def _season_frames(ergast: Ergast, season: int) -> Iterable[pd.DataFrame]:
    schedule = _with_rate_limit_retry(
        lambda: ergast.get_race_schedule(season=season, limit=1000),
        context=f"schedule for season {season}",
    )
    if schedule.empty:
        return

    for _, race_info in schedule.sort_values("round").iterrows():
        round_number = int(race_info["round"])
        response = _get_race_results_with_retry(ergast=ergast, season=season, round_number=round_number)
        if not response.content:
            continue

        frame = response.content[0].copy()
        keep_cols = [column for column in ERGAST_RESULT_COLUMNS if column in frame.columns]
        frame = frame[keep_cols]
        frame["season"] = int(race_info["season"])
        frame["round"] = round_number
        frame["raceName"] = race_info["raceName"]
        frame["raceDate"] = pd.to_datetime(race_info["raceDate"])
        frame["circuitId"] = race_info.get("circuitId")
        frame["circuitName"] = race_info.get("circuitName")
        yield frame


def _get_race_results_with_retry(ergast: Ergast, season: int, round_number: int):
    return _with_rate_limit_retry(
        lambda: ergast.get_race_results(season=season, round=round_number, limit=100),
        context=f"results for season {season}, round {round_number}",
    )


def _with_rate_limit_retry(callback, context: str):
    for attempt in range(6):
        try:
            result = callback()
            time.sleep(0.35)
            return result
        except ErgastInvalidRequestError as exc:
            if "Too Many Requests" not in str(exc) or attempt == 5:
                raise
            time.sleep(min(20, 2 ** attempt))

    raise RuntimeError(f"Unable to fetch {context}.")


def fetch_historical_results(start_season: int, end_season: int) -> FetchSummary:
    if start_season > end_season:
        raise ValueError("start_season must be less than or equal to end_season")

    ergast = Ergast(result_type="pandas", auto_cast=True)
    season_results = []

    for season in range(start_season, end_season + 1):
        season_results.extend(_season_frames(ergast=ergast, season=season))

    if not season_results:
        raise RuntimeError("No race data was returned by FastF1/Jolpica.")

    combined = pd.concat(season_results, ignore_index=True)
    combined["position"] = pd.to_numeric(combined["position"], errors="coerce")
    combined["grid"] = pd.to_numeric(combined["grid"], errors="coerce")
    combined["points"] = pd.to_numeric(combined["points"], errors="coerce").fillna(0.0)
    combined["driverCode"] = combined["driverCode"].fillna("")
    combined["driverName"] = (
        combined["givenName"].fillna("").str.strip() + " " + combined["familyName"].fillna("").str.strip()
    ).str.strip()
    combined["isWin"] = (combined["position"] == 1).astype(int)

    ensure_dir(RAW_DIR)
    combined.sort_values(["season", "round", "position"], inplace=True)
    combined.to_csv(RAW_RESULTS_PATH, index=False)

    return FetchSummary(
        start_season=start_season,
        end_season=end_season,
        row_count=len(combined),
        output_path=str(RAW_RESULTS_PATH),
    )
