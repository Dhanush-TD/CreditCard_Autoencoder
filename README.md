# Fraud Detection Using Autoencoders

Flag unusual card transactions with an unsupervised model. **No fraud labels are used for training
or for choosing the threshold**; labels are used only to score the result.

## Quick start
```bash
pip install -r requirements.txt

# 1) Real data: download Kaggle "Credit Card Fraud Detection" -> data/creditcard.csv
python run_pipeline.py --data data/creditcard.csv

#    or try it without downloading anything (synthetic stand-in, same schema)
python run_pipeline.py --synthetic

# 2) Dashboard
streamlit run app.py
```
Useful flags: `--train-on all` (fully label-free training, ~0.17% contamination), `--percentile 99.5`
(alert budget), `--backend torch|sklearn`, `--epochs`, `--seed`.

## What it does
| Step | Choice | Why |
|---|---|---|
| Split | **Chronological** 60/20/20 train/val/test | Deployment fits on the past and scores the future; random splits leak. |
| Features | V1–V28, `log1p(Amount)`, hour-of-day as sin/cos; standard-scaled on train | `Amount` is heavy-tailed; `Time` is seconds-since-start so only time-of-day is meaningful. |
| Model | Dense autoencoder 31→16→8→4→8→16→31 (PyTorch), early stopping | Small bottleneck forces it to learn only what normal looks like. |
| Score | Per-row mean squared reconstruction error | Fraud reconstructs poorly because the model never learned it. |
| Threshold | p-th percentile of scores on the **unlabelled validation window** (default 99.5) | Label-free; it is an explicit alert budget (~0.5% of traffic). |
| Baselines | Isolation Forest, One-Class SVM (same threshold rule) | Required comparison. |
| Explanation | Per-feature share of squared error + whether observed is above/below expected | Shown per transaction in the dashboard. |

## Label policy (read this)
* The scaler, models and threshold never see `Class` for fraud rows.
* Default `--train-on normal` drops `Class==1` rows from the training window ("train on normal only", as the brief says).
  This technically touches labels to *filter*; `--train-on all` removes even that, and is the realistic production setting.
* The oracle best-F1 in `metrics.json` uses test labels to pick a threshold. It is an optimistic ceiling, **not** a result.

## Outputs (`results/`)
`metrics.json` (precision/recall/F1/PR-AUC/ROC-AUC/caught, threshold trade-off), `evaluation.png`,
`flagged_transactions.csv` (with reasons), `autoencoder.joblib`, `dashboard_data.npz`.

## Backends
PyTorch is the primary implementation. If torch is not installed the autoencoder transparently uses
scikit-learn's `MLPRegressor(X→X)` with the same bottleneck. `metrics.json` records which backend ran.

## Tests
`pytest -q` (chronological split, no fraud in train, scaler fit on train only, threshold ignores labels,
metric arithmetic, explanation correctness, AE separates outliers).

## Status / honesty notes
* Development here used the **synthetic** generator in `fraudae/data.py`. Numbers on synthetic data say
  the pipeline works, not how it performs on real fraud. **Run on the Kaggle file and put your real numbers in WRITEUP.md.**
* The PyTorch code path was written to the standard API but not executed in the build environment (no torch there); the
  scikit-learn path was executed and tested. Run `python run_pipeline.py --synthetic --backend torch` once to confirm.
