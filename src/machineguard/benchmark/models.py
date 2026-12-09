from sklearn.neighbors import LocalOutlierFactor
from sklearn.svm import OneClassSVM

from machineguard.models.train import make_isolation_forest


LOF_NEIGHBORS = 20


def make_candidates():
    """Return fresh estimators with fixed baseline settings."""
    return {
        "Isolation Forest": make_isolation_forest(),
        "One-Class SVM": OneClassSVM(kernel="rbf", gamma="scale", nu=0.05),
        "LOF": LocalOutlierFactor(n_neighbors=LOF_NEIGHBORS, novelty=True),
    }


def score_healthy_training(estimator, scaled_healthy):
    """Return higher-is-healthier fitted scores in training-row order."""
    if isinstance(estimator, LocalOutlierFactor):
        return estimator.negative_outlier_factor_
    return estimator.decision_function(scaled_healthy)


def score_unseen(estimator, scaled_unseen):
    """Score unseen rows on the scale used to calibrate the estimator."""
    if isinstance(estimator, LocalOutlierFactor):
        return estimator.score_samples(scaled_unseen)
    return estimator.decision_function(scaled_unseen)
