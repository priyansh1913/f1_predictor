from __future__ import annotations

from dataclasses import dataclass

import joblib
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier, VotingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from f1_predictor.config import FEATURES_PATH, MODEL_PATH, MODELS_DIR
from f1_predictor.utils import ensure_dir


TARGET_COLUMN = "isWin"
MODEL_STAGES = ("pre_quali", "post_quali", "final_grid")
STAGE_EXCLUDED_PREFIXES = {
    "pre_quali": ("qualifying_", "grid_", "front_row_", "top_3_", "top_10_"),
    "post_quali": ("grid_penalty_", "grid_promotion_", "penalty_", "final_grid_"),
    "final_grid": (),
}
STAGE_EXCLUDED_COLUMNS = {
    "pre_quali": {"grid", "grid_position_num"},
    "post_quali": set(),
    "final_grid": set(),
}
IDENTIFIER_COLUMNS = [
    "season",
    "round",
    "raceDate",
    "raceName",
    "circuitName",
    "driverId",
    "driverCode",
    "driverName",
    "givenName",
    "familyName",
    "constructorId",
    "constructorName",
    "position",
    "grid",
    "points",
    "status",
    "did_finish",
    "dnf_flag",
    "finish_position_num",
    "grid_position_num",
    "mechanical_dnf_flag",
    "incident_dnf_flag",
]


@dataclass(frozen=True)
class TrainSummary:
    stage: str
    train_rows: int
    test_rows: int
    log_loss: float
    brier_score: float
    roc_auc: float
    top_1_accuracy: float
    output_path: str


@dataclass(frozen=True)
class BacktestSummary:
    stage: str
    races_evaluated: int
    log_loss: float
    brier_score: float
    roc_auc: float
    top_1_accuracy: float


def load_feature_dataset() -> pd.DataFrame:
    if not FEATURES_PATH.exists():
        raise FileNotFoundError(f"Feature dataset not found at {FEATURES_PATH}. Run build-dataset first.")
    return pd.read_csv(FEATURES_PATH, parse_dates=["raceDate"])


def get_feature_columns(df: pd.DataFrame, stage: str) -> tuple[list[str], list[str]]:
    _validate_stage(stage)
    excluded_columns = STAGE_EXCLUDED_COLUMNS[stage]
    excluded_prefixes = STAGE_EXCLUDED_PREFIXES[stage]
    feature_columns = [
        column
        for column in df.columns
        if column not in IDENTIFIER_COLUMNS + [TARGET_COLUMN]
        and column not in excluded_columns
        and not any(column.startswith(prefix) for prefix in excluded_prefixes)
    ]
    categorical_columns = [column for column in feature_columns if df[column].dtype == "object"]
    numeric_columns = [column for column in feature_columns if column not in categorical_columns]
    return numeric_columns, categorical_columns


def _validate_stage(stage: str) -> None:
    if stage not in MODEL_STAGES:
        raise ValueError(f"Unknown stage '{stage}'. Expected one of: {', '.join(MODEL_STAGES)}")


def _make_pipeline(numeric_columns: list[str], categorical_columns: list[str]) -> Pipeline:
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numeric",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric_columns,
            ),
            (
                "categorical",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                categorical_columns,
            ),
        ]
    )
    classifier = VotingClassifier(
        estimators=[
            (
                "hist_gb",
                HistGradientBoostingClassifier(
                    learning_rate=0.05,
                    max_depth=6,
                    max_iter=400,
                    min_samples_leaf=10,
                    random_state=42,
                ),
            ),
            (
                "rf",
                RandomForestClassifier(
                    n_estimators=500,
                    min_samples_leaf=3,
                    random_state=42,
                    n_jobs=-1,
                    class_weight="balanced_subsample",
                ),
            ),
            (
                "logreg",
                LogisticRegression(
                    C=1.5,
                    max_iter=2000,
                    class_weight="balanced",
                ),
            ),
        ],
        voting="soft",
    )
    calibrated = CalibratedClassifierCV(estimator=classifier, method="sigmoid", cv=3)
    return Pipeline(steps=[("preprocessor", preprocessor), ("classifier", calibrated)])


def _race_level_top_1_accuracy(test_df: pd.DataFrame, probabilities: pd.Series) -> float:
    scored = test_df[["season", "round", TARGET_COLUMN]].copy()
    scored["predicted_probability"] = probabilities
    predicted_winners = (
        scored.sort_values(["season", "round", "predicted_probability"], ascending=[True, True, False])
        .groupby(["season", "round"], as_index=False)
        .first()
    )
    actual_winners = scored[scored[TARGET_COLUMN] == 1][["season", "round"]].copy()
    if actual_winners.empty or predicted_winners.empty:
        return float("nan")
    merged = predicted_winners.merge(actual_winners.assign(actual_winner=1), on=["season", "round"], how="left")
    return float(merged["actual_winner"].fillna(0).mean())


def _compute_metrics(test_df: pd.DataFrame, probabilities: pd.Series) -> dict[str, float]:
    y_test = test_df[TARGET_COLUMN]
    return {
        "log_loss": float(log_loss(y_test, probabilities, labels=[0, 1])),
        "brier_score": float(brier_score_loss(y_test, probabilities)),
        "roc_auc": float(roc_auc_score(y_test, probabilities)),
        "top_1_accuracy": _race_level_top_1_accuracy(test_df=test_df, probabilities=probabilities),
    }


def _fit_bundle(train_df: pd.DataFrame, feature_df: pd.DataFrame, stage: str) -> dict:
    numeric_columns, categorical_columns = get_feature_columns(feature_df, stage=stage)
    pipeline = _make_pipeline(numeric_columns=numeric_columns, categorical_columns=categorical_columns)
    x_train = train_df[numeric_columns + categorical_columns]
    y_train = train_df[TARGET_COLUMN]
    pipeline.fit(x_train, y_train)
    return {
        "pipeline": pipeline,
        "numeric_columns": numeric_columns,
        "categorical_columns": categorical_columns,
    }


def train_winner_model(
    feature_df: pd.DataFrame | None = None,
    min_train_season: int | None = None,
    stage: str = "final_grid",
) -> TrainSummary:
    _validate_stage(stage)
    df = feature_df.copy() if feature_df is not None else load_feature_dataset()
    df = df[df["career_starts_before"] > 0].copy()
    if min_train_season is not None:
        df = df[df["season"] >= min_train_season].copy()
    if df.empty:
        raise RuntimeError("Feature dataset has no trainable rows after filtering.")

    max_season = int(df["season"].max())
    test_mask = df["season"] == max_season
    if test_mask.sum() < 20 and len(df["season"].unique()) > 1:
        latest_round = int(df.loc[df["season"] == max_season, "round"].max())
        test_mask = (df["season"] == max_season) & (df["round"] >= max(latest_round - 5, 1))

    train_df = df.loc[~test_mask].copy()
    test_df = df.loc[test_mask].copy()
    if train_df.empty or test_df.empty:
        raise RuntimeError("Need at least two time periods of data to train and validate the model.")

    bundle = _fit_bundle(train_df=train_df, feature_df=df, stage=stage)
    feature_columns = bundle["numeric_columns"] + bundle["categorical_columns"]
    probabilities = pd.Series(bundle["pipeline"].predict_proba(test_df[feature_columns])[:, 1], index=test_df.index)
    metrics = _compute_metrics(test_df=test_df, probabilities=probabilities)

    ensure_dir(MODELS_DIR)
    all_bundles = load_model_bundle(allow_missing=True)
    all_bundles[stage] = {
        **bundle,
        "train_seasons": sorted(train_df["season"].unique().tolist()),
        "test_seasons": sorted(test_df["season"].unique().tolist()),
        "metrics": metrics,
        "stage": stage,
    }
    joblib.dump(all_bundles, MODEL_PATH)

    return TrainSummary(
        stage=stage,
        train_rows=len(train_df),
        test_rows=len(test_df),
        log_loss=metrics["log_loss"],
        brier_score=metrics["brier_score"],
        roc_auc=metrics["roc_auc"],
        top_1_accuracy=metrics["top_1_accuracy"],
        output_path=str(MODEL_PATH),
    )


def train_all_stage_models(feature_df: pd.DataFrame | None = None, min_train_season: int | None = None) -> list[TrainSummary]:
    return [train_winner_model(feature_df=feature_df, min_train_season=min_train_season, stage=stage) for stage in MODEL_STAGES]


def walk_forward_backtest(
    feature_df: pd.DataFrame | None = None,
    min_train_season: int = 2021,
    stage: str = "final_grid",
    min_training_races: int = 12,
) -> BacktestSummary:
    _validate_stage(stage)
    df = feature_df.copy() if feature_df is not None else load_feature_dataset()
    df = df[(df["career_starts_before"] > 0) & (df["season"] >= min_train_season)].copy()
    race_keys = (
        df[["season", "round", "raceDate"]]
        .drop_duplicates()
        .sort_values(["season", "round", "raceDate"])
        .reset_index(drop=True)
    )

    all_predictions: list[pd.DataFrame] = []
    for _, race in race_keys.iterrows():
        test_mask = (df["season"] == race["season"]) & (df["round"] == race["round"])
        train_mask = (df["raceDate"] < race["raceDate"]) | (
            (df["raceDate"] == race["raceDate"]) & (~test_mask)
        )
        train_df = df[train_mask].copy()
        test_df = df[test_mask].copy()
        if train_df.empty or len(train_df[["season", "round"]].drop_duplicates()) < min_training_races:
            continue
        bundle = _fit_bundle(train_df=train_df, feature_df=df, stage=stage)
        feature_columns = bundle["numeric_columns"] + bundle["categorical_columns"]
        probabilities = bundle["pipeline"].predict_proba(test_df[feature_columns])[:, 1]
        scored = test_df[["season", "round", TARGET_COLUMN]].copy()
        scored["predicted_probability"] = probabilities
        all_predictions.append(scored)

    if not all_predictions:
        raise RuntimeError("Walk-forward backtest produced no evaluable races.")

    combined = pd.concat(all_predictions, ignore_index=True)
    metrics = _compute_metrics(test_df=combined, probabilities=combined["predicted_probability"])
    return BacktestSummary(
        stage=stage,
        races_evaluated=len(combined[["season", "round"]].drop_duplicates()),
        log_loss=metrics["log_loss"],
        brier_score=metrics["brier_score"],
        roc_auc=metrics["roc_auc"],
        top_1_accuracy=metrics["top_1_accuracy"],
    )


def load_model_bundle(stage: str = "final_grid", allow_missing: bool = False) -> dict:
    if not MODEL_PATH.exists():
        if allow_missing:
            return {}
        raise FileNotFoundError(f"Model not found at {MODEL_PATH}. Run train-model first.")
    bundles = joblib.load(MODEL_PATH)
    if stage not in bundles:
        if allow_missing:
            return bundles
        raise FileNotFoundError(f"Model stage '{stage}' not found in {MODEL_PATH}. Run train-model --stage {stage}.")
    return bundles if allow_missing else bundles[stage]
