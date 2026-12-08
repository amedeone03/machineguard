from math import isnan


# IMS Set 1, Bearing 4 X-axis scores from the current serving model.
DEGRADED_REFERENCE_SCORE = -0.22016255547240313  # Final 24 hours, 5th percentile.
HEALTHY_REFERENCE_SCORE = 0.13465645964755527  # Healthy training window, 95th percentile.


def compute_health_score(anomaly_score: float) -> float:
    """Linearly rescale an anomaly score to the calibrated 0–100 range."""
    if isnan(anomaly_score):
        raise ValueError("Anomaly score must not be NaN.")

    score = 100.0 * (
        (anomaly_score - DEGRADED_REFERENCE_SCORE)
        / (HEALTHY_REFERENCE_SCORE - DEGRADED_REFERENCE_SCORE)
    )
    return min(100.0, max(0.0, score))
