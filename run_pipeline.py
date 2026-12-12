from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve

from fraudae.data import FEATURE_NAMES, load_creditcard, make_synthetic, time_split
from fraudae.evaluate import metrics_at, oracle_best_f1, ranking_metrics, threshold_from_percentile
from fraudae.explain import reason_text, top_reasons
from fraudae.models import AutoencoderDetector, IsolationForestDetector, OneClassSVMDetector


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--data", help="path to Kaggle creditcard.csv")
    g.add_argument("--synthetic", action="store_true", help="use built-in synthetic stand-in data")
    ap.add_argument("--n-synthetic", type=int, default=100_000)
    ap.add_argument("--train-on", choices=["normal", "all"], default="normal")
    ap.add_argument("--percentile", type=float, default=99.5, help="threshold percentile on val scores")
    ap.add_argument("--backend", choices=["auto", "torch", "sklearn"], default="auto")
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    df = make_synthetic(a.n_synthetic, seed=a.seed) if a.synthetic else load_creditcard(a.data)
    sp = time_split(df, train_on=a.train_on)
    Xtr, Xva, Xte = sp.X("train"), sp.X("val"), sp.X("test")
    y = sp.test["Class"].to_numpy()
    print(f"data={'synthetic' if a.synthetic else a.data}  train={len(Xtr):,} val={len(Xva):,} "
          f"test={len(Xte):,} (test frauds={int(y.sum())})")

    models = {
        "Autoencoder": AutoencoderDetector(epochs=a.epochs, seed=a.seed, backend=a.backend),
        "Isolation Forest": IsolationForestDetector(seed=a.seed),
        "One-Class SVM": OneClassSVMDetector(seed=a.seed),
    }
    report, test_scores, val_scores = {}, {}, {}
    for name, m in models.items():
        t0 = time.time()
        m.fit(Xtr)
        val_scores[name], test_scores[name] = m.score(Xva), m.score(Xte)
        thr = threshold_from_percentile(val_scores[name], a.percentile)
        report[name] = dict(**metrics_at(test_scores[name], y, thr),
                            **ranking_metrics(test_scores[name], y),
                            oracle_best_f1=oracle_best_f1(test_scores[name], y),
                            fit_seconds=round(time.time() - t0, 1))
        r = report[name]
        print(f"{name:17s} P={r['precision']:.3f} R={r['recall']:.3f} F1={r['f1']:.3f} "
              f"caught={r['caught']} flagged={r['flagged']} PR-AUC={r['pr_auc']:.3f} "
              f"ROC-AUC={r['roc_auc']:.3f}  ({r['fit_seconds']}s)")

    ae = models["Autoencoder"]
    tradeoff = [dict(percentile=p, **metrics_at(test_scores["Autoencoder"], y,
                                                threshold_from_percentile(val_scores["Autoencoder"], p)))
                for p in (95, 98, 99, 99.5, 99.9)]

    recon = ae.reconstruct(Xte)
    reasons = top_reasons(Xte, recon, FEATURE_NAMES, k=3)
    thr_ae = report["Autoencoder"]["threshold"]
    flagged = np.where(test_scores["Autoencoder"] > thr_ae)[0]
    fl = sp.test.iloc[flagged][["Time", "Amount", "Class"]].copy()
    fl["ae_score"] = test_scores["Autoencoder"][flagged]
    fl["reasons"] = [reason_text(reasons[i]) for i in flagged]
    fl.sort_values("ae_score", ascending=False).to_csv(out / "flagged_transactions.csv", index_label="test_row")

    np.savez_compressed(out / "dashboard_data.npz", x_scaled=Xte.astype(np.float32),
                        x_recon=recon.astype(np.float32), y=y,
                        time=sp.test["Time"].to_numpy(), amount=sp.test["Amount"].to_numpy(),
                        **{f"test_{k}": v for k, v in test_scores.items()},
                        **{f"val_{k}": v for k, v in val_scores.items()})
    meta = dict(features=FEATURE_NAMES, models=list(models), percentile=a.percentile,
                train_on=a.train_on, backend=ae.backend, report=report, tradeoff=tradeoff,
                data="synthetic" if a.synthetic else Path(a.data).name)
    (out / "metrics.json").write_text(json.dumps(meta, indent=2))
    joblib.dump(dict(autoencoder=ae, scaler=sp.scaler, features=FEATURE_NAMES), out / "autoencoder.joblib")

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    for name in models:
        p, r, _ = precision_recall_curve(y, test_scores[name])
        ax[0].plot(r, p, label=f"{name} (AP={report[name]['pr_auc']:.2f})")
    ax[0].set(xlabel="Recall", ylabel="Precision", title="Precision–recall (test)")
    ax[0].legend()
    s = test_scores["Autoencoder"]
    bins = np.logspace(np.log10(s.min() + 1e-6), np.log10(s.max()), 60)
    ax[1].hist(s[y == 0], bins, alpha=.6, label="normal", density=True)
    ax[1].hist(s[y == 1], bins, alpha=.6, label="fraud (labels for display only)", density=True)
    ax[1].axvline(thr_ae, color="k", ls="--", label=f"threshold (p{a.percentile})")
    ax[1].set(xscale="log", xlabel="reconstruction error", title="Autoencoder score distribution")
    ax[1].legend()
    fig.tight_layout()
    fig.savefig(out / "evaluation.png", dpi=130)
    print("trade-off (autoencoder):")
    print(pd.DataFrame(tradeoff)[["percentile", "precision", "recall", "f1", "caught", "flagged"]].round(3).to_string(index=False))
    print(f"saved to {out}/")


if __name__ == "__main__":
    main()
