"""Metrics for held-out evaluation: AUROC, operating points with a threshold fixed on TRAIN data, Brier, ECE, early-exit, bootstrap CIs."""
import numpy as np
from sklearn.metrics import brier_score_loss, roc_auc_score, roc_curve

NAN = float("nan")


def auc(y, s):
    y = np.asarray(y)
    return float(roc_auc_score(y, s)) if len(set(y.tolist())) == 2 else NAN


def threshold_at_fpr(y, p, target):
    """Largest-recall score threshold that flags at most `target` of the clean models in (y, p)."""
    fpr, _, thr = roc_curve(y, p)
    t = thr[np.where(fpr <= target)[0][-1]]
    return float(t) if np.isfinite(t) else float("inf")  # inf => nothing flagged (works for any score scale)


def operating_point(y, p, thr):
    """(TPR, FPR) of `p >= thr`. Use a threshold chosen on training data, never on the test set."""
    y, flag = np.asarray(y), np.asarray(p) >= thr
    return (
        float(flag[y == 1].mean()) if (y == 1).any() else NAN,
        float(flag[y == 0].mean()) if (y == 0).any() else NAN,
    )


def brier(y, p):
    return float(brier_score_loss(y, p))


def ece(y, p, n_bins=5):
    """Expected Calibration Error across `n_bins` uniform probability bins."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    err = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p >= lo) & (p <= hi if hi == 1.0 else p < hi)
        if m.any():
            err += (m.sum() / len(y)) * abs(y[m].mean() - p[m].mean())
    return float(err)


def early_exit_stats(rows, y, skew_thr=0.20, abs_thr=1.5):
    """Evaluate QUICK_EXIT screening thresholds on cached features without running the full scan."""
    y = np.asarray(y, int)
    skip = np.array([(r["skew"] < skew_thr) and (r["abs_anom"] < abs_thr) for r in rows], bool)
    clean, bd = y == 0, y == 1
    return dict(
        skew_threshold=skew_thr,
        abs_threshold=abs_thr,
        n_clean=int(clean.sum()),
        clean_skipped=int((skip & clean).sum()),
        clean_skip_rate=float((skip & clean).sum() / clean.sum()) if clean.any() else NAN,
        n_bd=int(bd.sum()),
        bd_missed=int((skip & bd).sum()),
        bd_miss_rate=float((skip & bd).sum() / bd.sum()) if bd.any() else NAN,
        overall_skip_rate=float(skip.mean()) if len(skip) else NAN,
    )


def bootstrap_ci(y, s, fn=auc, n=2000, seed=0, alpha=0.05):
    """Percentile CI from resampling models (stratified). Wide for small zoos, which is the honest answer."""
    y, s = np.asarray(y), np.asarray(s)
    rng, pos, neg = np.random.RandomState(seed), np.where(y == 1)[0], np.where(y == 0)[0]
    if len(pos) == 0 or len(neg) == 0:
        return NAN, NAN
    vals = [fn(y[i], s[i]) for i in (np.r_[rng.choice(pos, len(pos)), rng.choice(neg, len(neg))] for _ in range(n))]
    return float(np.nanpercentile(vals, 100 * alpha / 2)), float(np.nanpercentile(vals, 100 * (1 - alpha / 2)))
