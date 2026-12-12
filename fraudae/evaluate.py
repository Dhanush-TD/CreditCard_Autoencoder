from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score


def threshold_from_percentile(val_scores: np.ndarray, pct: float = 99.5) -> float:
    return float(np.percentile(val_scores, pct))


def metrics_at(scores: np.ndarray, y: np.ndarray, thr: float) -> dict:
    flag = scores > thr
    tp = int((flag & (y == 1)).sum())
    fp = int((flag & (y == 0)).sum())
    fn = int((~flag & (y == 1)).sum())
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return dict(threshold=float(thr), precision=p, recall=r, f1=f1, tp=tp, fp=fp, fn=fn,
                flagged=int(flag.sum()), frauds=int((y == 1).sum()),
                caught=f"{tp}/{int((y == 1).sum())}")


def oracle_best_f1(scores: np.ndarray, y: np.ndarray) -> dict:
    p, r, t = precision_recall_curve(y, scores)
    f1 = 2 * p * r / np.clip(p + r, 1e-12, None)
    i = int(np.nanargmax(f1[:-1]))
    return dict(threshold=float(t[i]), precision=float(p[i]), recall=float(r[i]), f1=float(f1[i]))


def ranking_metrics(scores: np.ndarray, y: np.ndarray) -> dict:
    return dict(pr_auc=float(average_precision_score(y, scores)),
                roc_auc=float(roc_auc_score(y, scores)))
