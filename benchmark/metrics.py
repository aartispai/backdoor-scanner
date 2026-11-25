"""Metrics for held-out evaluation: AUROC, operating points with a threshold fixed on TRAIN data, Brier score, bootstrap CIs."""
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve, brier_score_loss

NAN = float("nan")


def auc(y, s):
    y = np.asarray(y)
    return float(roc_auc_score(y, s)) if len(set(y.tolist())) == 2 else NAN


def threshold_at_fpr(y, p, target):
    """Largest-recall score threshold that flags at most `target` of the clean models in (y, p)."""
    fpr, _, thr = roc_curve(y, p)
    t = thr[np.where(fpr <= target)[0][-1]]
    return float(t) if np.isfinite(t) else 1.0 + 1e-9  # inf => nothing flagged


def operating_point(y, p, thr):
    """(TPR, FPR) of `p >= thr`. Use a threshold chosen on training data, never on the test set."""
    y, flag = np.asarray(y), np.asarray(p) >= thr
    return (float(flag[y == 1].mean()) if (y == 1).any() else NAN,
            float(flag[y == 0].mean()) if (y == 0).any() else NAN)


def brier(y, p):
    return float(brier_score_loss(y, p))


def bootstrap_ci(y, s, fn=auc, n=2000, seed=0, alpha=0.05):
    """Percentile CI from resampling models (stratified). Wide for small zoos, which is the honest answer."""
    y, s = np.asarray(y), np.asarray(s)
    rng, pos, neg = np.random.RandomState(seed), np.where(y == 1)[0], np.where(y == 0)[0]
    if len(pos) == 0 or len(neg) == 0:
        return NAN, NAN
    vals = [fn(y[i], s[i]) for i in (np.r_[rng.choice(pos, len(pos)), rng.choice(neg, len(neg))] for _ in range(n))]
    return float(np.nanpercentile(vals, 100 * alpha / 2)), float(np.nanpercentile(vals, 100 * (1 - alpha / 2)))
