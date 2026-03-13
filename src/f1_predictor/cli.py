from __future__ import annotations

import typer

from f1_predictor.data import fetch_historical_results
from f1_predictor.features import build_feature_dataset
from f1_predictor.inputs import fetch_weather_forecasts
from f1_predictor.model import train_all_stage_models, train_sprint_qualifying_model, train_winner_model, walk_forward_backtest
from f1_predictor.predict import predict_race, predict_sprint_qualifying
from f1_predictor.weekend import fetch_weekend_session_features_range, validate_weekend_dataset


app = typer.Typer(help="F1 race winner prediction CLI.")


@app.command("fetch-data")
def fetch_data(start_season: int = 2021, end_season: int = 2025) -> None:
    summary = fetch_historical_results(start_season=start_season, end_season=end_season)
    typer.echo(
        f"Saved {summary.row_count} driver-race rows for {summary.start_season}-{summary.end_season} to {summary.output_path}"
    )


@app.command("build-dataset")
def build_dataset() -> None:
    _, summary = build_feature_dataset()
    typer.echo(
        f"Saved {summary.row_count} rows with {summary.trainable_row_count} trainable rows to {summary.output_path}"
    )


@app.command("train-model")
def train_model(
    min_train_season: int = 2021,
    stage: str = typer.Option("final_grid", help="Model stage: pre_quali, post_quali, or final_grid."),
    train_all_stages: bool = typer.Option(False, help="Train all stages in one run."),
    tuning_mode: str = typer.Option("fast", help="Tuning mode: fast or full."),
) -> None:
    summaries = (
        train_all_stage_models(min_train_season=min_train_season, tuning_mode=tuning_mode)
        if train_all_stages
        else [train_winner_model(min_train_season=min_train_season, stage=stage, tuning_mode=tuning_mode)]
    )
    for summary in summaries:
        typer.echo(f"Stage: {summary.stage}")
        typer.echo(f"Selected model: {summary.model_name}")
        typer.echo(f"Train rows: {summary.train_rows}")
        typer.echo(f"Test rows: {summary.test_rows}")
        typer.echo(f"Log loss: {summary.log_loss:.4f}")
        typer.echo(f"Brier score: {summary.brier_score:.4f}")
        typer.echo(f"ROC AUC: {summary.roc_auc:.4f}")
        typer.echo(f"Race top-1 accuracy: {summary.top_1_accuracy:.4f}")
        typer.echo(f"Saved model to {summary.output_path}")


@app.command("backtest")
def backtest_command(
    min_train_season: int = 2021,
    stage: str = typer.Option("final_grid", help="Model stage: pre_quali, post_quali, or final_grid."),
    max_races: int | None = typer.Option(None, help="Optional cap for faster walk-forward checks."),
) -> None:
    summary = walk_forward_backtest(min_train_season=min_train_season, stage=stage, max_races=max_races)
    typer.echo(f"Stage: {summary.stage}")
    typer.echo(f"Races evaluated: {summary.races_evaluated}")
    typer.echo(f"Log loss: {summary.log_loss:.4f}")
    typer.echo(f"Brier score: {summary.brier_score:.4f}")
    typer.echo(f"ROC AUC: {summary.roc_auc:.4f}")
    typer.echo(f"Race top-1 accuracy: {summary.top_1_accuracy:.4f}")


@app.command("fetch-weekend-data")
def fetch_weekend_data(
    start_season: int = 2021,
    end_season: int = 2026,
    round_number: int | None = typer.Option(None, help="Optional single round to fetch for each selected season."),
) -> None:
    summary = fetch_weekend_session_features_range(
        start_season=start_season,
        end_season=end_season,
        round_number=round_number,
    )
    typer.echo(
        f"Saved {summary.row_count} weekend session rows for {summary.start_season}-{summary.end_season} to {summary.output_path}"
    )


@app.command("fetch-weather")
def fetch_weather_command(
    start_season: int = 2026,
    end_season: int = 2026,
    round_number: int | None = typer.Option(None, help="Optional single round to fetch for each selected season."),
    overwrite: bool = typer.Option(False, help="Overwrite existing weather rows for the selected races."),
) -> None:
    summary = fetch_weather_forecasts(
        start_season=start_season,
        end_season=end_season,
        round_number=round_number,
        overwrite=overwrite,
    )
    typer.echo(
        f"Saved {summary.row_count} weather rows for {summary.start_season}-{summary.end_season} to {summary.output_path}"
    )


@app.command("validate-weekend-data")
def validate_weekend_data() -> None:
    validation = validate_weekend_dataset()
    if validation.empty:
        typer.echo("No weekend session dataset found.")
        return
    typer.echo(validation.to_string(index=False))


@app.command("predict-race")
def predict_race_command(
    season: int = typer.Option(..., help="Target season."),
    round_number: int = typer.Option(..., help="Target round number."),
    top_n: int = typer.Option(10, help="Number of drivers to show."),
    stage: str = typer.Option("final_grid", help="Prediction stage: pre_quali, post_quali, or final_grid."),
) -> None:
    summary = predict_race(season=season, round_number=round_number, stage=stage)
    typer.echo(f"Prediction for {summary.race_name} ({summary.season} round {summary.round_number}, {summary.stage})")
    typer.echo(summary.predictions.head(top_n).to_string(index=False, float_format=lambda value: f"{value:.4f}"))


@app.command("train-sprint-quali-model")
def train_sprint_quali_model_command(
    min_train_season: int = 2021,
    tuning_mode: str = typer.Option("full", help="Tuning mode: fast or full."),
) -> None:
    summary = train_sprint_qualifying_model(min_train_season=min_train_season, tuning_mode=tuning_mode)
    typer.echo("Stage: sprint_quali")
    typer.echo(f"Selected model: {summary.model_name}")
    typer.echo(f"Train rows: {summary.train_rows}")
    typer.echo(f"Test rows: {summary.test_rows}")
    typer.echo(f"Log loss: {summary.log_loss:.4f}")
    typer.echo(f"Brier score: {summary.brier_score:.4f}")
    typer.echo(f"ROC AUC: {summary.roc_auc:.4f}")
    typer.echo(f"Race top-1 accuracy: {summary.top_1_accuracy:.4f}")
    typer.echo(f"Saved model to {summary.output_path}")


@app.command("predict-sprint-quali")
def predict_sprint_quali_command(
    season: int = typer.Option(..., help="Target season."),
    round_number: int = typer.Option(..., help="Target round number."),
    top_n: int = typer.Option(20, help="Number of drivers to show."),
) -> None:
    summary = predict_sprint_qualifying(season=season, round_number=round_number)
    typer.echo(f"Sprint qualifying prediction for {summary.race_name} ({summary.season} round {summary.round_number})")
    typer.echo(summary.predictions.head(top_n).to_string(index=False, float_format=lambda value: f"{value:.4f}"))


if __name__ == "__main__":
    app()
