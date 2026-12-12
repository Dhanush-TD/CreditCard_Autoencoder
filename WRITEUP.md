# Write-up: Autoencoder Fraud Detection

> **Status:** Sections 1, 2 and 4 are final. Section 3 currently shows results on the *synthetic* stand-in
> dataset (pipeline validation only). After running on the Kaggle data, replace the tables with real numbers.

## 1. Approach
Fraud is ~0.17% of the Kaggle data, so supervised learning is starved of positives and cannot recognise
fraud types it has not seen. Instead we model *normal* behaviour and flag deviations. A dense autoencoder
(31→16→8→4→8→16→31) is trained to reconstruct normal transactions through a 4-unit bottleneck. It can only
reconstruct patterns it learned, so transactions unlike normal traffic reconstruct badly. The anomaly score is the
mean squared reconstruction error. Isolation Forest (random-partition isolation) and a One-Class SVM (RBF boundary
around normal data) serve as baselines.

Design decisions worth defending:
* **Chronological split.** Train on the earliest 60%, calibrate on the next 20%, test on the final 20%. Fraud patterns
  drift, so evaluating on the future is the honest test.
* **Label discipline.** Labels never enter fitting, scaling or thresholding. The default also filters known fraud out of
  the training window; `--train-on all` shows robustness to ~0.2% contamination.
* **Per-transaction explanations.** The error is decomposed by feature, giving an analyst a concrete reason
  ("V14 lower than expected, 19% of error"). On synthetic data, the top-3 reasons for every caught fraud included a feature
  that was actually manipulated, with the correct direction.

## 2. Threshold choice and trade-offs
The threshold is the p-th percentile of reconstruction error on the validation window (no labels). This turns an arbitrary
number into an *alert budget*: p99.5 means roughly 0.5% of normal traffic will be flagged. Lower percentiles
catch more fraud but multiply false alarms; higher ones are cleaner but miss subtle fraud. Because precision is
diluted by the huge normal class (at 0.2% base rate even a 0.5% false-positive rate yields more false alarms than frauds),
the choice should be driven by the relative cost of a missed fraud vs an analyst review, which is a business input.
Limits: percentile thresholds assume the future resembles the validation window, so they need periodic recalibration.
If fraud arrives in bursts, the alert volume spikes (which is itself a useful signal).

## 3. Results (SYNTHETIC data, test window, threshold = p99.5 of validation)
| Model | Precision | Recall | F1 | Caught | Flagged | PR-AUC | ROC-AUC |
|---|---|---|---|---|---|---|---|
| Autoencoder | 0.088 | 0.220 | 0.126 | 9/41 | 102 | 0.047 | 0.931 |
| Isolation Forest | 0.000 | 0.000 | 0.000 | 0/41 | 78 | 0.002 | 0.559 |
| One-Class SVM | 0.058 | 0.146 | 0.083 | 6/41 | 103 | 0.033 | 0.800 |

Autoencoder threshold trade-off:

| Threshold | Flagged | Caught | Precision | Recall |
|---|---|---|---|---|
| p95 | 776 | 23/41 | 0.030 | 0.561 |
| p98 | 326 | 15/41 | 0.046 | 0.366 |
| p99 | 172 | 12/41 | 0.070 | 0.293 |
| p99.5 | 102 | 9/41 | 0.088 | 0.220 |
| p99.9 | 11 | 2/41 | 0.182 | 0.049 |

Reading these: the autoencoder ranks fraud far better than the baselines here (ROC-AUC 0.93 vs
0.56 / 0.80). Absolute precision is low because the base rate is tiny and the
synthetic fraud is deliberately subtle. **These do not predict real-data performance.** On the real dataset expect different numbers;
report the PR-AUC (not just ROC-AUC or accuracy, which are misleading at this imbalance).

## 4. Limitations and next steps
* Single run, one seed; ~40 test frauds on synthetic data means high variance. Report mean ± std over several seeds on real data.
* V1–V28 are anonymised PCA components, so explanations name components, not business concepts. With raw features
  (merchant, geography, velocity) the explanations would be far more useful.
* Try: denoising / variational autoencoder, wider or narrower bottleneck, per-feature error weighting, ensembling AE with Isolation Forest.
* Report fully label-free results (`--train-on all`) alongside the default.
