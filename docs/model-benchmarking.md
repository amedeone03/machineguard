# Model benchmarking

The offline benchmark compares three healthy-only anomaly detectors on the same
Bearing 4 X-axis history. [Back to MachineGuard](../README.md)

## Protocol

Isolation Forest, RBF One-Class SVM, and novelty Local Outlier Factor (LOF) use
the same [seven features](health-and-evaluation.md#features-and-anomaly-score)
and a shared scaler fitted on the 969 assumed-healthy observations before
November 15, 2003. Each model uses its own healthy-score 5th-percentile
threshold and flags scores strictly below it. Novelty LOF uses fitted training
factors for the healthy calibration and novelty scores for the unseen rows.

A benchmark warning confirms on the third consecutive raw anomaly flag. A
gap over 20 minutes or a nonqualifying observation breaks the streak. Lead is
measured from the first post-cutoff confirmation to the final recorded
measurement. Scoring latency comes from the original local batch pass and
excludes scaling and serialization.

## Recorded results

| Detector | Warning lead | Assumed-healthy / total warnings | Post-cutoff flagged | Flag changes | Mean scoring time |
| --- | ---: | ---: | ---: | ---: | ---: |
| Isolation Forest | 194.62 h | 4 / 23 | 65.46% | 135 | 0.00819 ms/row |
| One-Class SVM | 250.69 h | 1 / 27 | 76.16% | 185 | 0.00191 ms/row |
| Local Outlier Factor | 202.29 h | 0 / 29 | 73.29% | 171 | 0.00269 ms/row |

Cross-model lead times use model-specific raw anomaly flags. The **194.62 h**
Isolation Forest benchmark lead and the **205.12 h** Bearing 4 result use
different warning signals. The latter uses MachineGuard's calibrated,
smoothed health states and the same three-reading persistence rule.
[Health evaluation](health-and-evaluation.md#historical-evaluation)

The first SVM warning lasted three readings. LOF recorded the fewest
assumed-healthy warning episodes, and Isolation Forest had the fewest flag
changes. Isolation Forest remains the serving model because the downstream
health thresholds and analytics were calibrated against it. The comparison
covers one recording, and assumed-healthy warnings are counted in the fitting
window. Switching detectors would require independent validation and
recalibration.

## Reproduce the comparison

From the repository root with local MLflow configured:

```bash
python -m machineguard.benchmark.run --output-json benchmark-results.json
```

Add `--no-mlflow` for offline use. The
`machineguard-anomaly-benchmark` experiment records the dataset fingerprint,
parameters, metrics, and detector/scaler bundles separately from serving runs.
