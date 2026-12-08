import json
from importlib.resources import files
from math import isfinite

import numpy as np
import pandas as pd

from machineguard.models.train import HEALTHY_TRAIN_END, ML_FEATURES


MAD_TO_SCALE = 1.4826
IQR_TO_SCALE = 1.349
RELATIVE_SCALE_FLOOR = np.sqrt(np.finfo(float).eps)


def build_healthy_feature_baseline(measurements: pd.DataFrame) -> dict:
    """Build feature references using the same cutoff as model training."""
    timestamps = pd.to_datetime(measurements["timestamp"], format="ISO8601")
    healthy = measurements.loc[timestamps < HEALTHY_TRAIN_END, ML_FEATURES]
    if healthy.empty:
        raise ValueError("The healthy baseline requires observations before the training cutoff.")

    baseline = {}
    for feature in ML_FEATURES:
        values = healthy[feature].to_numpy(dtype=float, na_value=np.nan)
        values = values[np.isfinite(values)]
        center = scale = method = None
        if values.size:
            center = float(np.median(values))
            floor = max(1.0, abs(center)) * RELATIVE_SCALE_FLOOR
            mad_scale = float(np.median(np.abs(values - center)) * MAD_TO_SCALE)
            if mad_scale > floor:
                scale, method = mad_scale, "mad"
            else:
                lower, upper = np.quantile(values, [0.25, 0.75])
                iqr_scale = float((upper - lower) / IQR_TO_SCALE)
                if iqr_scale > floor:
                    scale, method = iqr_scale, "iqr"
        baseline[feature] = {"center": center, "scale": scale, "scale_method": method}
    return baseline


def load_healthy_feature_baseline() -> dict:
    """Load the packaged IMS Set 1, Bearing 4 X-axis reference."""
    resource = files("machineguard.models").joinpath("healthy_feature_baseline.json")
    return json.loads(resource.read_text(encoding="utf-8"))


def compute_feature_deviations(features, baseline: dict) -> list[dict]:
    """Compare each model feature with its healthy median and robust spread."""
    deviations = []
    for feature in ML_FEATURES:
        value = features.get(feature)
        value = float(value) if pd.notna(value) and isfinite(value) else None
        reference = baseline.get(feature, {})
        center, scale = reference.get("center"), reference.get("scale")
        difference = deviation = direction = None
        if value is not None and center is not None:
            difference = value - center
            direction = "above" if difference > 0 else "below" if difference < 0 else "at"
            if scale is not None and scale > 0:
                deviation = difference / scale
        deviations.append({
            "feature": feature,
            "value": value,
            "healthy_reference": center,
            "difference": difference,
            "deviation": deviation,
            "direction": direction,
        })
    return deviations


def rank_degradation_drivers(deviations: list[dict]) -> list[dict]:
    """Rank comparable deviations by absolute size, then by feature name."""
    return sorted(
        (row for row in deviations if row["deviation"] is not None),
        key=lambda row: (-abs(row["deviation"]), row["feature"]),
    )


if __name__ == "__main__":
    measurements = pd.read_csv("data/processed/ims_set1_bearing4_x_features.csv")
    print(json.dumps(build_healthy_feature_baseline(measurements), indent=2, allow_nan=False))
