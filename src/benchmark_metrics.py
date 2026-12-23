import numpy as np
from scipy import stats

from .structure import TARGETS


def metrics(y, p, groups, target):
    if not (np.isfinite(y).all() and np.isfinite(p).all()):
        raise ValueError("Nonfinite results")
    err = p.astype(float) - y
    denom = np.linalg.norm(y)
    centered = ((y - y.mean()) ** 2).sum()
    varies = len(y) > 1 and np.ptp(y) > 0 and np.ptp(p) > 0
    regret = []
    hits = []
    sign = -1 if target == "rmsd_A" else 1
    for group in np.unique(groups):
        idx = np.flatnonzero(groups == group)
        if len(idx) < 2:
            continue
        order = idx[np.argsort(-sign * p[idx], kind="stable")]
        best = (sign * y[idx]).max()
        regret.append(best - sign * y[order[0]])
        if len(idx) > 5:
            hits.append(float((sign * y[order[:5]]).max() == best))
    return dict(
        rmse=float(np.sqrt(np.mean(err**2))),
        mae=float(np.mean(abs(err))),
        relative_l2=float(np.linalg.norm(err) / denom) if denom else None,
        r2=float(1 - err @ err / centered) if centered else None,
        pearson=float(stats.pearsonr(y, p).statistic) if varies else None,
        spearman=float(stats.spearmanr(y, p).statistic) if varies else None,
        kendall=float(stats.kendalltau(y, p).statistic) if varies else None,
        top1_regret=float(np.mean(regret)) if regret else None,
        top5_success=float(np.mean(hits)) if hits else None,
        ranking_groups=len(regret),
        top5_groups=len(hits),
    )


def evaluate(y, p, groups):
    return {
        t: metrics(y[:, i].astype(float), p[:, i].astype(float), groups, t)
        for i, t in enumerate(TARGETS)
    }
