"""Stage 6: metrics, paired tests, bootstrap intervals, calibration, thresholds."""

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    precision_recall_fscore_support,
    roc_auc_score,
)


def binary_metrics(y, p, tau=0.5):
    y, p = np.asarray(y).astype(int), np.asarray(p, dtype=float)
    yhat = (p >= tau).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, yhat, labels=[0, 1]).ravel()
    prec, rec, f1, _ = precision_recall_fscore_support(y, yhat, average="binary", zero_division=0)
    both = len(np.unique(y)) == 2
    return {
        "accuracy": float(accuracy_score(y, yhat)),
        "precision": float(prec),
        "recall": float(rec),
        "f1": float(f1),
        "fpr": float(fp / max(fp + tn, 1)),
        "fnr": float(fn / max(fn + tp, 1)),
        "pr_auc": float(average_precision_score(y, p)) if both else None,
        "roc_auc": float(roc_auc_score(y, p)) if both else None,
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
    }


def mcnemar(y, pred_a, pred_b):
    from statsmodels.stats.contingency_tables import mcnemar as _m

    y = np.asarray(y)
    a_ok, b_ok = pred_a == y, pred_b == y
    table = [
        [int(np.sum(a_ok & b_ok)), int(np.sum(a_ok & ~b_ok))],
        [int(np.sum(~a_ok & b_ok)), int(np.sum(~a_ok & ~b_ok))],
    ]
    b, c = table[0][1], table[1][0]
    if b + c == 0:  # identical predictions: no evidence of a difference
        return {"b": 0, "c": 0, "chi2": 0.0, "p": 1.0}
    res = _m(table, exact=False, correction=True)
    return {"b": b, "c": c, "chi2": float(res.statistic), "p": float(res.pvalue)}


def holm(pvalues, alpha=0.05):
    from statsmodels.stats.multitest import multipletests

    reject, p_adj, _, _ = multipletests(pvalues, alpha=alpha, method="holm")
    return reject.tolist(), p_adj.tolist()


def bootstrap_f1(y, yhat, n=1000, seed=0):
    y, yhat = np.asarray(y), np.asarray(yhat)
    rng, scores = np.random.default_rng(seed), []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        scores.append(
            precision_recall_fscore_support(y[i], yhat[i], average="binary", zero_division=0)[2]
        )
    lo, hi = np.percentile(scores, [2.5, 97.5])
    return [float(lo), float(hi)]


def ece(y, p, bins=10):
    y, p = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    edges, total, curve = np.linspace(0, 1, bins + 1), 0.0, []
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        m = (p >= lo) & ((p < hi) if hi < 1 else (p <= hi))
        if m.any():
            total += m.mean() * abs(y[m].mean() - p[m].mean())
            curve.append([float(p[m].mean()), float(y[m].mean()), int(m.sum())])
    return float(total), curve


def threshold_sweep(y, p):
    out = []
    taus = (0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9)
    for tau in taus:
        m = binary_metrics(y, p, tau)
        out.append(
            {
                "tau": float(tau),
                "precision": m["precision"],
                "recall": m["recall"],
                "f1": m["f1"],
                "fpr": m["fpr"],
                "flagged_pct": float(100 * np.mean(np.asarray(p) >= tau)),
            }
        )
    return out


def largest_tau_for_recall(y, p, target=0.95):
    """Largest threshold whose recall on (y, p) is at least `target`.
    Exact: uses the scores of the unsafe pairs, not a coarse grid."""
    y, p = np.asarray(y).astype(int), np.asarray(p, dtype=float)
    pos = np.sort(p[y == 1])[::-1]
    if len(pos) == 0:
        return None
    k = int(np.ceil(target * len(pos)))
    return float(pos[k - 1])


def pr_curve(y, p):
    prec, rec, _ = precision_recall_curve(y, p)
    return rec.tolist(), prec.tolist()


def subset_rates(df, p, by, tau=0.5):
    """Recall on unsafe and FPR on safe pairs within each group of column `by`."""
    yhat = (np.asarray(p) >= tau).astype(int)
    out = {}
    for k, idx in df.groupby(by).indices.items():
        y, yh = df["label"].values[idx], yhat[idx]
        n1, n0 = int((y == 1).sum()), int((y == 0).sum())
        out[str(k)] = {
            "unsafe": n1,
            "detected": int(((y == 1) & (yh == 1)).sum()),
            "recall": float(((y == 1) & (yh == 1)).sum() / n1) if n1 else None,
            "safe": n0,
            "false_positives": int(((y == 0) & (yh == 1)).sum()),
            "fpr": float(((y == 0) & (yh == 1)).sum() / n0) if n0 else None,
        }
    return out
