import argparse
import json
from pathlib import Path

import pandas as pd

from machineguard.models.health import compute_health_score
from machineguard.models.inference import get_latest_run, load_logged_model
from machineguard.models.rul import RUL_END_OF_LIFE_SCORE, RUL_WINDOW, estimate_rul
from machineguard.models.smoothing import smooth_health_scores
from machineguard.models.train import ML_FEATURES


def evaluate_rul_history(estimates: pd.DataFrame) -> pd.DataFrame:
    """Compare completed predictions with time to the last recorded measurement."""
    history = estimates.copy()
    index = history.index
    final_timestamp = index[-1] if len(index) else pd.NaT
    history["actual_remaining_hours"] = (final_timestamp - index).total_seconds() / 3600
    history["signed_error_hours"] = history["rul_hours"] - history["actual_remaining_hours"]
    history["absolute_error_hours"] = history["signed_error_hours"].abs()
    return history


def summarize_rul_history(history: pd.DataFrame) -> dict:
    """Summarize retrospective errors over forecasts that were issued."""
    available = history.loc[history["rul_available"]]
    has_estimates = not available.empty
    final_timestamp = history.index[-1] if not history.empty else None
    final_rul = history["rul_hours"].iloc[-1] if not history.empty else None
    return {
        "measurements": len(history),
        "available_estimates": len(available),
        "coverage": len(available) / len(history) if len(history) else None,
        "first_available_timestamp": available.index[0] if has_estimates else None,
        "last_available_timestamp": available.index[-1] if has_estimates else None,
        "final_recorded_measurement_timestamp": final_timestamp,
        "final_rul_hours": float(final_rul) if pd.notna(final_rul) else None,
        "mae_hours": float(available["absolute_error_hours"].mean()) if has_estimates else None,
        "median_absolute_error_hours": (
            float(available["absolute_error_hours"].median()) if has_estimates else None
        ),
        "signed_bias_hours": (
            float(available["signed_error_hours"].mean()) if has_estimates else None
        ),
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate experimental bearing RUL.")
    parser.add_argument(
        "--csv", type=Path, default=Path("data/processed/ims_set1_bearing4_x_features.csv")
    )
    parser.add_argument("--run-id", help="Serving MLflow run ID. Defaults to the latest finished run.")
    parser.add_argument("--predictions-csv", type=Path, help="Write the per-measurement evaluation.")
    args = parser.parse_args()

    features = pd.read_csv(args.csv, parse_dates=["timestamp"]).set_index("timestamp").sort_index()
    run_id = args.run_id or get_latest_run()
    model = load_logged_model(run_id, "isolation_forest")
    scaler = load_logged_model(run_id, "scaler")
    anomaly_scores = model.decision_function(scaler.transform(features[ML_FEATURES]))
    health = pd.Series(anomaly_scores, index=features.index).map(compute_health_score)
    smoothed = smooth_health_scores(health)
    history = evaluate_rul_history(estimate_rul(smoothed))
    if args.predictions_csv is not None:
        history.insert(0, "smoothed_health_score", smoothed.to_numpy())
        history.to_csv(args.predictions_csv, index_label="timestamp")

    report = {
        "feature_csv": str(args.csv),
        "serving_run_id": run_id,
        "window_hours": RUL_WINDOW.total_seconds() / 3600,
        "end_of_life_health_score": RUL_END_OF_LIFE_SCORE,
        **summarize_rul_history(history),
    }
    print(json.dumps(report, indent=2, default=lambda timestamp: timestamp.isoformat()))


if __name__ == "__main__":
    main()
