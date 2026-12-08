import numpy as np
import polars as pl
from sklearn.linear_model import LogisticRegression

from xirescore.rescoring import rescore


def test_softplus_result_is_positive_and_matches_neg_log1mp():
    rng = np.random.default_rng(42)
    X = rng.normal(size=(40, 4))
    y = np.array([0] * 20 + [1] * 20)
    X[20:] += 2.0

    clf = LogisticRegression(random_state=0).fit(X, y)
    df_x = pl.DataFrame(X, schema=[f"f{i}" for i in range(4)])

    res_logit = rescore([clf], df_x, rescore_col="rescore", apply_logit=True, apply_softplus=False, max_cpu=1)
    res_sp = rescore([clf], df_x, rescore_col="rescore", apply_logit=True, apply_softplus=True, max_cpu=1)

    probs = clf.predict_proba(X)[:, 1]
    expected_sp = -np.log1p(-np.clip(probs, 1e-15, 1.0 - 1e-15))

    sp_vals = res_sp["rescore"].to_numpy()
    logit_vals = res_logit["rescore"].to_numpy()

    assert np.all(np.isfinite(sp_vals))
    assert np.all(sp_vals > 0.0)
    np.testing.assert_allclose(sp_vals, expected_sp, rtol=1e-6, atol=1e-7)
    # Strictly monotonic with respect to logit / probability ordering
    assert np.array_equal(np.argsort(sp_vals), np.argsort(logit_vals))

