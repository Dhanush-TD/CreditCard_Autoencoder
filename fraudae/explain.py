from __future__ import annotations

import numpy as np


def error_contributions(x_scaled: np.ndarray, x_recon: np.ndarray) -> np.ndarray:
    se = (x_scaled - x_recon) ** 2
    return se / np.clip(se.sum(axis=1, keepdims=True), 1e-12, None)


def top_reasons(x_scaled, x_recon, names, k=3) -> list[list[dict]]:
    share = error_contributions(x_scaled, x_recon)
    out = []
    for i in range(len(share)):
        order = np.argsort(share[i])[::-1][:k]
        out.append([dict(feature=names[j], share=float(share[i, j]),
                         observed=float(x_scaled[i, j]), expected=float(x_recon[i, j]),
                         direction="higher" if x_scaled[i, j] > x_recon[i, j] else "lower")
                    for j in order])
    return out


def reason_text(reasons: list[dict]) -> str:
    return "; ".join(f"{r['feature']} {r['direction']} than expected ({r['share']:.0%} of error)"
                     for r in reasons)
