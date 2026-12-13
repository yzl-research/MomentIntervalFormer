"""Pure NumPy/SciPy exploratory fold-interval and dependence-aware statistical helpers."""

import math

import numpy as np
from scipy.stats import t as t_dist
from scipy.stats import ttest_rel


def holm_bonferroni(pvals):
    """Return Holm-Bonferroni adjusted p-values preserving original list order."""
    m = len(pvals)
    if m == 0:
        return []
    indexed = sorted(enumerate(pvals), key=lambda kv: kv[1])
    adj = [0.0] * m
    running_max = 0.0
    for rank, (orig_i, p) in enumerate(indexed):
        val = min(1.0, float(p) * (m - rank))
        running_max = max(running_max, val)
        adj[orig_i] = round(running_max, 6)
    return adj


def summarize_folds(vals_a, vals_b=None, name_a="AUROC", name_b="AUPRC"):
    """Compute sample mean, ddof=1 standard deviation, and exploratory 95% fold-dispersion interval."""
    arr_a = np.asarray(vals_a, dtype=np.float64)
    n = len(arr_a)
    m_a = float(arr_a.mean())
    s_a = float(arr_a.std(ddof=1)) if n > 1 else 0.0
    tcrit = float(t_dist.ppf(0.975, df=n - 1)) if n > 1 else 0.0
    half_a = tcrit * s_a / math.sqrt(max(n, 1)) if n > 1 else 0.0
    out = {
        "raw1": [round(float(v), 4) for v in arr_a],
        "m1": round(m_a, 2),
        "s1": round(s_a, 2),
        "ci1": [round(m_a - half_a, 2), round(m_a + half_a, 2)],
        "metric1": name_a,
    }
    if vals_b is not None:
        arr_b = np.asarray(vals_b, dtype=np.float64)
        m_b = float(arr_b.mean())
        s_b = float(arr_b.std(ddof=1)) if n > 1 else 0.0
        half_b = tcrit * s_b / math.sqrt(max(n, 1)) if n > 1 else 0.0
        out.update(
            {
                "raw2": [round(float(v), 4) for v in arr_b],
                "m2": round(m_b, 2),
                "s2": round(s_b, 2),
                "ci2": [round(m_b - half_b, 2), round(m_b + half_b, 2)],
                "metric2": name_b,
            }
        )
    return out


def paired_test_summary(cand_raw, ref_raw):
    """Legacy uncorrected two-sided paired t-test and Cohen's d (ddof=1); use nadeau_bengio_corrected_t for CV folds."""
    a = np.asarray(cand_raw, dtype=np.float64)
    b = np.asarray(ref_raw, dtype=np.float64)
    diff = b - a
    sd = float(diff.std(ddof=1)) if len(diff) > 1 else 0.0
    d_val = float(diff.mean() / sd) if sd > 1e-12 else 0.0
    _, p_val = ttest_rel(b, a)
    return {"p_t": round(float(p_val), 6), "cohen_d": round(d_val, 2)}


def nadeau_bengio_corrected_t(cand_raw, ref_raw, test_train_ratio):
    """Exploratory Nadeau-Bengio (2003) overlap-corrected paired t-test across CV folds."""
    a = np.asarray(cand_raw, dtype=np.float64)
    b = np.asarray(ref_raw, dtype=np.float64)
    k = len(b)
    diff = b - a
    sd = float(diff.std(ddof=1)) if k > 1 else 0.0
    d_val = float(diff.mean() / sd) if sd > 1e-12 else 0.0
    if k <= 1:
        return {"p_nb": 1.0, "cohen_d": 0.0, "wins": int(np.sum(diff > 0.0)), "k": int(k)}
    var_diff = float(diff.var(ddof=1))
    se_corr = math.sqrt((1.0 / k + float(test_train_ratio)) * var_diff)
    if se_corr <= 1e-12:
        p_val = 1.0 if abs(float(diff.mean())) <= 1e-12 else 0.0
    else:
        t_stat = abs(float(diff.mean()) / se_corr)
        p_val = float(2.0 * t_dist.sf(t_stat, df=k - 1))
    return {
        "p_nb": round(p_val, 6),
        "cohen_d": round(d_val, 2),
        "wins": int(np.sum(diff > 0.0)),
        "k": int(k),
    }
