from __future__ import annotations

from dataclasses import dataclass
from importlib.util import find_spec

import joblib
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    VotingClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, mean_absolute_error, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from f1_predictor.config import FEATURES_PATH, MODEL_PATH, MODELS_DIR
from f1_predictor.utils import ensure_dir


TARGET_COLUMN = "isWin"
MODEL_STAGES = ("pre_quali", "post_quali", "final_grid")
SPRINT_QUALI_STAGE = "sprint_quali"
SUPPORTED_MODEL_STAGES = MODEL_STAGES + (SPRINT_QUALI_STAGE,)
STAGE_EXCLUDED_PREFIXES = {
    "pre_quali": ("qualifying_", "grid_", "front_row_", "top_3_", "top_10_"),
    "post_quali": ("grid_penalty_", "grid_promotion_", "penalty_", "final_grid_"),
    "final_grid": (),
    "sprint_quali": (
        "sprint_",
        "qualifying_",
        "grid_",
        "front_row_",
        "top_3_",
        "top_10_",
        "final_grid_",
        "penalty_",
    ),
}
STAGE_EXCLUDED_COLUMNS = {
    "pre_quali": {"grid", "grid_position_num"},
    "post_quali": set(),
    "final_grid": set(),
    "sprint_quali": {"grid", "grid_position_num", "position", "finish_position_num"},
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
    model_name: str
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
    if stage not in SUPPORTED_MODEL_STAGES:
        raise ValueError(f"Unknown stage '{stage}'. Expected one of: {', '.join(SUPPORTED_MODEL_STAGES)}")


def _make_preprocessor(numeric_columns: list[str], categorical_columns: list[str]) -> ColumnTransformer:
    return ColumnTransformer(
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


def _make_pipeline(
    numeric_columns: list[str],
    categorical_columns: list[str],
    estimator,
) -> Pipeline:
    preprocessor = _make_preprocessor(numeric_columns=numeric_columns, categorical_columns=categorical_columns)
    calibrated = CalibratedClassifierCV(estimator=estimator, method="sigmoid", cv=3)
    return Pipeline(steps=[("preprocessor", preprocessor), ("classifier", calibrated)])


def _make_regression_pipeline(
    numeric_columns: list[str],
    categorical_columns: list[str],
):
    preprocessor = _make_preprocessor(numeric_columns=numeric_columns, categorical_columns=categorical_columns)
    regressor = HistGradientBoostingRegressor(
        learning_rate=0.04,
        max_depth=8,
        max_iter=500,
        min_samples_leaf=8,
        random_state=42,
    )
    return Pipeline(steps=[("preprocessor", preprocessor), ("regressor", regressor)])


def _fit_auxiliary_models(
    train_df: pd.DataFrame,
    feature_columns: list[str],
    numeric_columns: list[str],
    categorical_columns: list[str],
) -> dict:
    classifier_config = dict(
        learning_rate=0.04,
        max_depth=8,
        max_iter=500,
        min_samples_leaf=8,
        random_state=42,
    )
    finish_probability_pipeline = _make_pipeline(
        numeric_columns=numeric_columns,
        categorical_columns=categorical_columns,
        estimator=HistGradientBoostingClassifier(**classifier_config),
    )
    finish_probability_pipeline.fit(train_df[feature_columns], train_df["did_finish"].astype(int))

    podium_probability_pipeline = _make_pipeline(
        numeric_columns=numeric_columns,
        categorical_columns=categorical_columns,
        estimator=HistGradientBoostingClassifier(**classifier_config),
    )
    podium_probability_pipeline.fit(
        train_df[feature_columns],
        (pd.to_numeric(train_df["finish_position_num"], errors="coerce") <= 3).fillna(False).astype(int),
    )

    top_10_probability_pipeline = _make_pipeline(
        numeric_columns=numeric_columns,
        categorical_columns=categorical_columns,
        estimator=HistGradientBoostingClassifier(**classifier_config),
    )
    top_10_probability_pipeline.fit(
        train_df[feature_columns],
        (pd.to_numeric(train_df["finish_position_num"], errors="coerce") <= 10).fillna(False).astype(int),
    )

    finish_position_train = train_df.dropna(subset=["finish_position_num"]).copy()
    finish_position_pipeline = None
    finish_position_mae = None
    if not finish_position_train.empty:
        finish_position_pipeline = _make_regression_pipeline(
            numeric_columns=numeric_columns,
            categorical_columns=categorical_columns,
        )
        finish_position_pipeline.fit(
            finish_position_train[feature_columns],
            finish_position_train["finish_position_num"],
        )
        preds = finish_position_pipeline.predict(finish_position_train[feature_columns])
        finish_position_mae = float(mean_absolute_error(finish_position_train["finish_position_num"], preds))

    return {
        "finish_probability_pipeline": finish_probability_pipeline,
        "podium_probability_pipeline": podium_probability_pipeline,
        "top_10_probability_pipeline": top_10_probability_pipeline,
        "finish_position_pipeline": finish_position_pipeline,
        "finish_position_mae": finish_position_mae,
    }


def _candidate_estimators() -> list[tuple[str, object]]:
    candidates: list[tuple[str, object]] = [
        (
            "voting_ensemble",
            VotingClassifier(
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
            ),
        ),
        (
            "hist_gradient_boosting",
            HistGradientBoostingClassifier(
                learning_rate=0.04,
                max_depth=8,
                max_iter=500,
                min_samples_leaf=8,
                random_state=42,
            ),
        ),
        (
            "extra_trees",
            ExtraTreesClassifier(
                n_estimators=700,
                min_samples_leaf=2,
                random_state=42,
                n_jobs=-1,
                class_weight="balanced_subsample",
            ),
        ),
        (
            "random_forest",
            RandomForestClassifier(
                n_estimators=700,
                min_samples_leaf=3,
                random_state=42,
                n_jobs=-1,
                class_weight="balanced_subsample",
            ),
        ),
        (
            "logistic_regression",
            LogisticRegression(
                C=1.5,
                max_iter=2000,
                class_weight="balanced",
            ),
        ),
    ]

    if find_spec("catboost") is not None:
        from catboost import CatBoostClassifier

        candidates.append(
            (
                "catboost",
                CatBoostClassifier(
                    iterations=700,
                    depth=8,
                    learning_rate=0.03,
                    loss_function="Logloss",
                    eval_metric="Logloss",
                    verbose=False,
                    random_seed=42,
                ),
            )
        )
    if find_spec("xgboost") is not None:
        from xgboost import XGBClassifier

        candidates.append(
            (
                "xgboost",
                XGBClassifier(
                    n_estimators=700,
                    max_depth=8,
                    learning_rate=0.03,
                    subsample=0.9,
                    colsample_bytree=0.8,
                    reg_lambda=1.0,
                    min_child_weight=2,
                    objective="binary:logistic",
                    eval_metric="logloss",
                    random_state=42,
                    n_jobs=-1,
                ),
            )
        )
    if find_spec("lightgbm") is not None:
        from lightgbm import LGBMClassifier

        candidates.append(
            (
                "lightgbm",
                LGBMClassifier(
                    n_estimators=700,
                    learning_rate=0.03,
                    num_leaves=31,
                    subsample=0.9,
                    colsample_bytree=0.8,
                    random_state=42,
                    n_jobs=-1,
                ),
            )
        )
    return candidates

def _get_candidate_estimators(tuning_mode: str) -> list[tuple[str, object]]:
    if tuning_mode not in {"fast", "full"}:
        raise ValueError("tuning_mode must be 'fast' or 'full'")
    base_candidates = _candidate_estimators()
    if tuning_mode == "fast":
        preferred = {
            "hist_gradient_boosting",
            "random_forest",
            "catboost",
            "xgboost",
            "lightgbm",
        }
        return [candidate for candidate in base_candidates if candidate[0] in preferred]
    return base_candidates + _tuned_candidate_estimators()


def _tuned_candidate_estimators() -> list[tuple[str, object]]:
    candidates: list[tuple[str, object]] = [
        (
            "hist_gradient_boosting_deep",
            HistGradientBoostingClassifier(
                learning_rate=0.03,
                max_depth=10,
                max_iter=800,
                min_samples_leaf=6,
                l2_regularization=0.05,
                random_state=42,
            ),
        ),
        (
            "hist_gradient_boosting_wide",
            HistGradientBoostingClassifier(
                learning_rate=0.05,
                max_depth=7,
                max_iter=1000,
                min_samples_leaf=4,
                l2_regularization=0.01,
                random_state=42,
            ),
        ),
        (
            "random_forest_tuned",
            RandomForestClassifier(
                n_estimators=1200,
                min_samples_leaf=2,
                max_features="sqrt",
                random_state=42,
                n_jobs=-1,
                class_weight="balanced_subsample",
            ),
        ),
        (
            "extra_trees_tuned",
            ExtraTreesClassifier(
                n_estimators=1200,
                min_samples_leaf=1,
                max_features="sqrt",
                random_state=42,
                n_jobs=-1,
                class_weight="balanced_subsample",
            ),
        ),
    ]

    if find_spec("catboost") is not None:
        from catboost import CatBoostClassifier

        candidates.extend(
            [
                (
                    "catboost_depth8",
                    CatBoostClassifier(
                        iterations=1000,
                        depth=8,
                        learning_rate=0.03,
                        l2_leaf_reg=5.0,
                        loss_function="Logloss",
                        eval_metric="Logloss",
                        verbose=False,
                        random_seed=42,
                    ),
                ),
                (
                    "catboost_depth10",
                    CatBoostClassifier(
                        iterations=1400,
                        depth=10,
                        learning_rate=0.02,
                        l2_leaf_reg=7.0,
                        loss_function="Logloss",
                        eval_metric="Logloss",
                        verbose=False,
                        random_seed=42,
                    ),
                ),
            ]
        )
    if find_spec("xgboost") is not None:
        from xgboost import XGBClassifier

        candidates.extend(
            [
                (
                    "xgboost_tuned_a",
                    XGBClassifier(
                        n_estimators=1200,
                        max_depth=8,
                        learning_rate=0.02,
                        subsample=0.9,
                        colsample_bytree=0.75,
                        reg_lambda=1.5,
                        reg_alpha=0.1,
                        min_child_weight=1,
                        objective="binary:logistic",
                        eval_metric="logloss",
                        random_state=42,
                        n_jobs=-1,
                    ),
                ),
                (
                    "xgboost_tuned_b",
                    XGBClassifier(
                        n_estimators=900,
                        max_depth=6,
                        learning_rate=0.03,
                        subsample=0.85,
                        colsample_bytree=0.85,
                        reg_lambda=2.0,
                        reg_alpha=0.2,
                        min_child_weight=2,
                        objective="binary:logistic",
                        eval_metric="logloss",
                        random_state=42,
                        n_jobs=-1,
                    ),
                ),
            ]
        )
    if find_spec("lightgbm") is not None:
        from lightgbm import LGBMClassifier

        candidates.extend(
            [
                (
                    "lightgbm_tuned_a",
                    LGBMClassifier(
                        n_estimators=1200,
                        learning_rate=0.02,
                        num_leaves=63,
                        min_child_samples=8,
                        subsample=0.9,
                        colsample_bytree=0.75,
                        reg_lambda=1.0,
                        random_state=42,
                        n_jobs=-1,
                        verbosity=-1,
                    ),
                ),
                (
                    "lightgbm_tuned_b",
                    LGBMClassifier(
                        n_estimators=900,
                        learning_rate=0.03,
                        num_leaves=31,
                        min_child_samples=5,
                        subsample=0.85,
                        colsample_bytree=0.85,
                        reg_lambda=2.0,
                        random_state=42,
                        n_jobs=-1,
                        verbosity=-1,
                    ),
                ),
            ]
        )
    return candidates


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


def _split_train_validation(train_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    race_keys = (
        train_df[["season", "round", "raceDate"]]
        .drop_duplicates()
        .sort_values(["season", "round", "raceDate"])
        .reset_index(drop=True)
    )
    if len(race_keys) < 8:
        return train_df.copy(), train_df.copy()
    validation_races = max(6, len(race_keys) // 5)
    validation_keys = race_keys.tail(validation_races)[["season", "round"]]
    key_frame = validation_keys.assign(_is_validation=True)
    tagged = train_df.merge(key_frame, on=["season", "round"], how="left")
    validation_df = tagged[tagged["_is_validation"] == True].drop(columns="_is_validation").copy()
    fit_df = tagged[tagged["_is_validation"] != True].drop(columns="_is_validation").copy()
    if fit_df.empty or validation_df.empty:
        return train_df.copy(), train_df.copy()
    return fit_df, validation_df


def _metrics_sort_key(metrics: dict[str, float]) -> tuple[float, float, float, float]:
    return (
        metrics["log_loss"],
        metrics["brier_score"],
        -metrics["roc_auc"],
        -metrics["top_1_accuracy"],
    )


def _fit_bundle(
    train_df: pd.DataFrame,
    feature_df: pd.DataFrame,
    stage: str,
    tuning_mode: str = "fast",
    fit_auxiliary: bool = True,
) -> dict:
    numeric_columns, categorical_columns = get_feature_columns(feature_df, stage=stage)
    feature_columns = numeric_columns + categorical_columns
    fit_df, validation_df = _split_train_validation(train_df)
    candidate_metrics: dict[str, dict[str, float]] = {}
    best_name = ""
    best_estimator = None
    best_metrics: dict[str, float] | None = None

    for name, estimator in _get_candidate_estimators(tuning_mode=tuning_mode):
        pipeline = _make_pipeline(
            numeric_columns=numeric_columns,
            categorical_columns=categorical_columns,
            estimator=clone(estimator),
        )
        pipeline.fit(fit_df[feature_columns], fit_df[TARGET_COLUMN])
        validation_probabilities = pd.Series(
            pipeline.predict_proba(validation_df[feature_columns])[:, 1],
            index=validation_df.index,
        )
        metrics = _compute_metrics(test_df=validation_df, probabilities=validation_probabilities)
        candidate_metrics[name] = metrics
        if best_metrics is None or _metrics_sort_key(metrics) < _metrics_sort_key(best_metrics):
            best_name = name
            best_estimator = clone(estimator)
            best_metrics = metrics

    if best_estimator is None:
        raise RuntimeError("No candidate estimators were available for training.")

    pipeline = _make_pipeline(
        numeric_columns=numeric_columns,
        categorical_columns=categorical_columns,
        estimator=best_estimator,
    )
    pipeline.fit(train_df[feature_columns], train_df[TARGET_COLUMN])
    if fit_auxiliary:
        auxiliary_models = _fit_auxiliary_models(
            train_df=train_df,
            feature_columns=feature_columns,
            numeric_columns=numeric_columns,
            categorical_columns=categorical_columns,
        )
    else:
        auxiliary_models = {
            "finish_probability_pipeline": None,
            "podium_probability_pipeline": None,
            "top_10_probability_pipeline": None,
            "finish_position_pipeline": None,
            "finish_position_mae": None,
        }
    return {
        "model_name": best_name,
        "pipeline": pipeline,
        "numeric_columns": numeric_columns,
        "categorical_columns": categorical_columns,
        "candidate_metrics": candidate_metrics,
        "validation_metrics": best_metrics,
        **auxiliary_models,
    }


def train_winner_model(
    feature_df: pd.DataFrame | None = None,
    min_train_season: int | None = None,
    stage: str = "final_grid",
    tuning_mode: str = "fast",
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

    bundle = _fit_bundle(
        train_df=train_df,
        feature_df=df,
        stage=stage,
        tuning_mode=tuning_mode,
        fit_auxiliary=stage != SPRINT_QUALI_STAGE,
    )
    feature_columns = bundle["numeric_columns"] + bundle["categorical_columns"]
    probabilities = pd.Series(bundle["pipeline"].predict_proba(test_df[feature_columns])[:, 1], index=test_df.index)
    metrics = _compute_metrics(test_df=test_df, probabilities=probabilities)

    ensure_dir(MODELS_DIR)
    all_bundles = load_model_bundle(allow_missing=True)
    finish_model_metrics = {}
    finish_feature_columns = bundle["numeric_columns"] + bundle["categorical_columns"]
    if bundle.get("finish_probability_pipeline") is not None:
        finish_probability = pd.Series(
            bundle["finish_probability_pipeline"].predict_proba(test_df[finish_feature_columns])[:, 1],
            index=test_df.index,
        )
        finish_model_metrics = _compute_metrics(
            test_df=test_df.assign(isWin=test_df["did_finish"].astype(int)),
            probabilities=finish_probability,
        )
    finish_position_metrics = {}
    if bundle.get("finish_position_pipeline") is not None:
        finish_position_test = test_df.dropna(subset=["finish_position_num"]).copy()
        if not finish_position_test.empty:
            finish_predictions = bundle["finish_position_pipeline"].predict(finish_position_test[finish_feature_columns])
            finish_position_metrics = {
                "mae": float(mean_absolute_error(finish_position_test["finish_position_num"], finish_predictions))
            }

    all_bundles[stage] = {
        **bundle,
        "train_seasons": sorted(train_df["season"].unique().tolist()),
        "test_seasons": sorted(test_df["season"].unique().tolist()),
        "metrics": metrics,
        "finish_model_metrics": finish_model_metrics,
        "finish_position_metrics": finish_position_metrics,
        "stage": stage,
    }
    joblib.dump(all_bundles, MODEL_PATH)

    return TrainSummary(
        stage=stage,
        model_name=bundle["model_name"],
        train_rows=len(train_df),
        test_rows=len(test_df),
        log_loss=metrics["log_loss"],
        brier_score=metrics["brier_score"],
        roc_auc=metrics["roc_auc"],
        top_1_accuracy=metrics["top_1_accuracy"],
        output_path=str(MODEL_PATH),
    )


def train_all_stage_models(
    feature_df: pd.DataFrame | None = None,
    min_train_season: int | None = None,
    tuning_mode: str = "fast",
) -> list[TrainSummary]:
    return [
        train_winner_model(
            feature_df=feature_df,
            min_train_season=min_train_season,
            stage=stage,
            tuning_mode=tuning_mode,
        )
        for stage in MODEL_STAGES
    ]


def train_sprint_qualifying_model(
    feature_df: pd.DataFrame | None = None,
    min_train_season: int | None = None,
    tuning_mode: str = "full",
) -> TrainSummary:
    df = feature_df.copy() if feature_df is not None else load_feature_dataset()
    sprint_position = pd.to_numeric(df.get("sprint_qualifying_position"), errors="coerce")
    sprint_df = df[sprint_position.notna()].copy()
    if sprint_df.empty:
        raise RuntimeError("No sprint qualifying rows are available. Fetch sprint weekends and rebuild the dataset first.")
    sprint_df[TARGET_COLUMN] = (pd.to_numeric(sprint_df["sprint_qualifying_position"], errors="coerce") == 1).astype(int)
    return train_winner_model(
        feature_df=sprint_df,
        min_train_season=min_train_season,
        stage=SPRINT_QUALI_STAGE,
        tuning_mode=tuning_mode,
    )


def walk_forward_backtest(
    feature_df: pd.DataFrame | None = None,
    min_train_season: int = 2021,
    stage: str = "final_grid",
    min_training_races: int = 12,
    max_races: int | None = None,
    tuning_mode: str = "fast",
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
    evaluated_races = 0
    for _, race in race_keys.iterrows():
        test_mask = (df["season"] == race["season"]) & (df["round"] == race["round"])
        train_mask = (df["raceDate"] < race["raceDate"]) | (
            (df["raceDate"] == race["raceDate"]) & (~test_mask)
        )
        train_df = df[train_mask].copy()
        test_df = df[test_mask].copy()
        if train_df.empty or len(train_df[["season", "round"]].drop_duplicates()) < min_training_races:
            continue
        bundle = _fit_bundle(train_df=train_df, feature_df=df, stage=stage, tuning_mode="fast")
        feature_columns = bundle["numeric_columns"] + bundle["categorical_columns"]
        probabilities = bundle["pipeline"].predict_proba(test_df[feature_columns])[:, 1]
        scored = test_df[["season", "round", TARGET_COLUMN]].copy()
        scored["predicted_probability"] = probabilities
        all_predictions.append(scored)
        evaluated_races += 1
        if max_races is not None and evaluated_races >= max_races:
            break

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
