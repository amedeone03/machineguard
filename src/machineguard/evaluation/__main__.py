import argparse
import json
from pathlib import Path

import pandas as pd

from machineguard.evaluation.predictive_metrics import (
    CONSECUTIVE_READINGS,
    MAX_MEASUREMENT_GAP,
    evaluate_degradation,
)
from machineguard.models.health import classify_health_state, compute_health_score
from machineguard.models.inference import get_latest_run, load_logged_model
from machineguard.models.smoothing import smooth_health_scores
from machineguard.models.train import HEALTHY_TRAIN_END, ML_FEATURES


def main():
    parser = argparse.ArgumentParser(description="Evaluate historical bearing warnings.")
    parser.add_argument(
        "--csv", type=Path, default=Path("data/processed/ims_set1_bearing4_x_features.csv")
    )
    parser.add_argument("--run-id", help="Serving MLflow run ID. Defaults to the latest finished run.")
    args = parser.parse_args()

    features = pd.read_csv(args.csv, parse_dates=["timestamp"]).set_index("timestamp").sort_index()
    run_id = args.run_id or get_latest_run()
    model = load_logged_model(run_id, "isolation_forest")
    scaler = load_logged_model(run_id, "scaler")
    anomaly_scores = model.decision_function(scaler.transform(features[ML_FEATURES]))
    health_scores = pd.Series(anomaly_scores, index=features.index).map(compute_health_score)
    states = pd.DataFrame({
        "health_state": health_scores.map(classify_health_state, na_action="ignore"),
        "smoothed_health_state": smooth_health_scores(health_scores).map(
            classify_health_state, na_action="ignore"
        ),
    })

    report = {
        "feature_csv": str(args.csv),
        "serving_run_id": run_id,
        "measurements": len(states),
        "healthy_cutoff_timestamp": HEALTHY_TRAIN_END,
        "persistence_readings": CONSECUTIVE_READINGS,
        "maximum_gap_minutes": MAX_MEASUREMENT_GAP.total_seconds() / 60,
        **evaluate_degradation(states, healthy_cutoff=HEALTHY_TRAIN_END),
    }
    print(json.dumps(report, indent=2, default=lambda timestamp: timestamp.isoformat()))


if __name__ == "__main__":
    main()
