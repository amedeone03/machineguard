import argparse
import hashlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from uuid import uuid4

import joblib
import mlflow
import numpy as np
import pandas as pd
import sklearn
from sklearn.preprocessing import StandardScaler

from machineguard.benchmark.models import (
    LOF_NEIGHBORS,
    make_candidates,
    score_healthy_training,
    score_unseen,
)
from machineguard.evaluation.predictive_metrics import (
    CONSECUTIVE_READINGS,
    MAX_MEASUREMENT_GAP,
    WARNING_STATES,
    compute_detected_fraction,
    compute_lead_time,
    find_episode_confirmations,
)
from machineguard.models.train import (
    HEALTHY_THRESHOLD_PERCENTILE,
    HEALTHY_TRAIN_END,
    ML_FEATURES,
)
from machineguard.settings import benchmark_tracking_uri

EXPERIMENT_NAME = "machineguard-anomaly-benchmark"
DEFAULT_CSV = Path("data/processed/ims_set1_bearing4_x_features.csv")


def evaluate_flags(flags):
    states = flags.map({False: "NORMAL", True: "DEGRADING"})
    warnings = find_episode_confirmations(states, WARNING_STATES)
    first_warning = next((t for t in warnings if t >= HEALTHY_TRAIN_END), None)
    return {
        "first_sustained_warning_timestamp": first_warning.isoformat() if first_warning is not None else None,
        "warning_lead_time_hours": compute_lead_time(first_warning, flags.index[-1]),
        "false_warning_episodes": sum(t < HEALTHY_TRAIN_END for t in warnings),
        "total_warning_episodes": len(warnings),
        "degraded_period_detected_fraction": compute_detected_fraction(states, HEALTHY_TRAIN_END),
        "flag_transitions": int(np.count_nonzero(flags.to_numpy()[1:] != flags.to_numpy()[:-1])),
    }


def benchmark_models(features):
    index = features.index
    if not isinstance(index, pd.DatetimeIndex) or not (
        index.is_monotonic_increasing and index.is_unique
    ):
        raise ValueError("Benchmark data requires unique, ascending measurement timestamps.")
    healthy = index < HEALTHY_TRAIN_END
    if healthy.sum() <= LOF_NEIGHBORS or healthy.all():
        raise ValueError(f"Benchmark requires over {LOF_NEIGHBORS} healthy rows and post-cutoff data.")

    raw_healthy = features.loc[healthy, ML_FEATURES]
    raw_post_cutoff = features.loc[~healthy, ML_FEATURES]
    scaler = StandardScaler()
    scaled_healthy = scaler.fit_transform(raw_healthy)
    scaled_post_cutoff = scaler.transform(raw_post_cutoff)

    for model_name, estimator in make_candidates().items():
        start = perf_counter()
        estimator.fit(scaled_healthy)
        training_seconds = perf_counter() - start

        start = perf_counter()
        healthy_scores = score_healthy_training(estimator, scaled_healthy)
        post_start = perf_counter()
        post_scores = score_unseen(estimator, scaled_post_cutoff)
        end = perf_counter()
        scoring_seconds = end - start
        threshold = float(np.percentile(healthy_scores, HEALTHY_THRESHOLD_PERCENTILE))
        flags = pd.Series(np.concatenate((healthy_scores, post_scores)) < threshold, index=index)

        bundle = io.BytesIO()
        joblib.dump({
            "estimator": estimator,
            "scaler": scaler,
            "features": ML_FEATURES,
            "healthy_threshold": threshold,
            "unseen_score_method": "score_samples" if model_name == "LOF" else "decision_function",
        }, bundle, compress=3)
        artifact = bundle.getvalue()
        yield {
            "model": model_name,
            "parameters": estimator.get_params(),
            "healthy_threshold": threshold,
            "training_seconds": training_seconds,
            "scoring_seconds": scoring_seconds,
            "mean_scoring_ms": 1000 * scoring_seconds / len(index),
            "post_cutoff_mean_scoring_ms": 1000 * (end - post_start) / len(post_scores),
            "serialized_bundle_bytes": len(artifact),
            **evaluate_flags(flags),
        }, artifact


def log_benchmark_run(experiment_id, benchmark_id, metadata, result, artifact):
    with mlflow.start_run(experiment_id=experiment_id, run_name=result["model"]) as run:
        mlflow.set_tag("benchmark_id", benchmark_id)
        mlflow.log_params({"model": result["model"], **metadata, **result["parameters"]})
        mlflow.log_metrics({key: value for key, value in result.items() if isinstance(value, (int, float))})
        mlflow.log_dict(result, "benchmark.json")
        with TemporaryDirectory() as directory:
            bundle = Path(directory) / "detector.joblib"
            bundle.write_bytes(artifact)
            mlflow.log_artifact(str(bundle))
        return run.info.run_id


def main(argv=None):
    parser = argparse.ArgumentParser(description="Benchmark healthy-only anomaly detectors.")
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    parser.add_argument("--output-json", type=Path)
    parser.add_argument("--no-mlflow", action="store_true", help="Run without logging to MLflow.")
    args = parser.parse_args(argv)

    csv_bytes = args.csv.read_bytes()
    features = (
        pd.read_csv(io.BytesIO(csv_bytes), parse_dates=["timestamp"])
        .set_index("timestamp").sort_index()
    )
    metadata = {
        "dataset_sha256": hashlib.sha256(csv_bytes).hexdigest(),
        "measurements": len(features),
        "healthy_rows": int((features.index < HEALTHY_TRAIN_END).sum()),
        "healthy_cutoff": HEALTHY_TRAIN_END.isoformat(),
        "features": ",".join(ML_FEATURES),
        "scaler": "StandardScaler fit on healthy rows only",
        "threshold_percentile": HEALTHY_THRESHOLD_PERCENTILE,
        "persistence_readings": CONSECUTIVE_READINGS,
        "maximum_gap_minutes": MAX_MEASUREMENT_GAP.total_seconds() / 60,
        "sklearn_version": sklearn.__version__,
    }
    experiment_id = None
    benchmark_id = uuid4().hex
    if not args.no_mlflow:
        mlflow.set_tracking_uri(benchmark_tracking_uri())
        experiment_id = mlflow.set_experiment(EXPERIMENT_NAME).experiment_id

    results = []
    for result, artifact in benchmark_models(features):
        if experiment_id is not None:
            result["mlflow_run_id"] = log_benchmark_run(
                experiment_id, benchmark_id, metadata, result, artifact
            )
        results.append(result)

    columns = {
        "model": "Model",
        "healthy_threshold": "Threshold",
        "first_sustained_warning_timestamp": "First sustained warning",
        "warning_lead_time_hours": "Lead h",
        "false_warning_episodes": "False warnings",
        "total_warning_episodes": "Warnings",
        "degraded_period_detected_fraction": "Coverage",
        "flag_transitions": "Flag changes",
        "training_seconds": "Fit s",
        "scoring_seconds": "Score s",
        "mean_scoring_ms": "Mean ms/row",
        "serialized_bundle_bytes": "Bundle bytes",
    }
    table = pd.DataFrame(results)[list(columns)].rename(columns=columns)
    print(table.to_string(index=False, na_rep="N/A", formatters={"Coverage": "{:.2%}".format}))
    if args.output_json is not None:
        report = {"benchmark_id": benchmark_id, "metadata": metadata, "results": results}
        args.output_json.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
