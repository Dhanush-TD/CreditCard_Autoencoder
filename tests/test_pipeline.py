import numpy as np
import pytest

from fraudae.data import FEATURE_NAMES, engineer, make_synthetic, time_split
from fraudae.evaluate import metrics_at, threshold_from_percentile
from fraudae.explain import error_contributions, top_reasons
from fraudae.models import AutoencoderDetector


@pytest.fixture(scope="module")
def df():
    return make_synthetic(8000, seed=1)


def test_schema(df):
    assert {"Time", "Amount", "Class"} <= set(df.columns)
    assert engineer(df).shape[1] == len(FEATURE_NAMES)


def test_time_split_is_chronological_and_train_has_no_fraud(df):
    sp = time_split(df, "normal")
    assert sp.train["Time"].max() <= sp.val["Time"].min() <= sp.val["Time"].max() <= sp.test["Time"].min()
    assert sp.train["Class"].sum() == 0
    assert time_split(df, "all").train["Class"].sum() > 0 or df["Class"].sum() < 5


def test_scaler_fit_on_train_only(df):
    sp = time_split(df, "normal")
    assert np.allclose(sp.X("train").mean(axis=0), 0, atol=1e-6)


def test_threshold_ignores_labels():
    s = np.random.default_rng(0).exponential(size=10_000)
    assert threshold_from_percentile(s, 99) == pytest.approx(np.percentile(s, 99))


def test_metrics_known_case():
    scores = np.array([0.1, 0.2, 0.9, 0.8, 0.3])
    y = np.array([0, 0, 1, 0, 1])
    m = metrics_at(scores, y, 0.5)
    assert (m["tp"], m["fp"], m["fn"]) == (1, 1, 1)
    assert m["precision"] == 0.5 and m["recall"] == 0.5


def test_explanations_sum_to_one_and_find_the_culprit():
    x = np.zeros((1, 5)); x[0, 3] = 8.0
    xr = np.zeros((1, 5))
    assert error_contributions(x, xr).sum() == pytest.approx(1.0)
    r = top_reasons(x, xr, list("abcde"), k=1)[0][0]
    assert r["feature"] == "d" and r["direction"] == "higher"


def test_autoencoder_scores_outliers_higher(df):
    sp = time_split(df, "normal")
    ae = AutoencoderDetector(epochs=15, backend="sklearn").fit(sp.X("train"))
    s_norm = ae.score(sp.X("val"))
    outlier = np.full((50, len(FEATURE_NAMES)), 6.0, dtype=np.float32)
    assert ae.score(outlier).mean() > 3 * s_norm.mean()
