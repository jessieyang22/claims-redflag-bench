"""Metrics for triage: ranking, calibration, top-k precision, and a cost-weighted score."""
import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score


def precision_at_k(y, score, k_share: float) -> float:
    """Fraud rate among the top k_share of claims by score."""
    y = np.asarray(y)
    n = max(1, int(round(len(y) * k_share)))
    idx = np.argsort(-np.asarray(score), kind="stable")[:n]
    return float(y[idx].mean())


def lift_at_k(y, score, k_share: float) -> float:
    return precision_at_k(y, score, k_share) / float(np.mean(y))


def recall_at_k(y, score, k_share: float) -> float:
    y = np.asarray(y)
    n = max(1, int(round(len(y) * k_share)))
    idx = np.argsort(-np.asarray(score), kind="stable")[:n]
    return float(y[idx].sum() / max(1, y.sum()))


def ece(y, p, bins: int = 10) -> float:
    """Expected calibration error with equal-count bins."""
    y, p = np.asarray(y), np.asarray(p)
    order = np.argsort(p)
    total = 0.0
    for chunk in np.array_split(order, bins):
        if len(chunk):
            total += len(chunk) / len(y) * abs(y[chunk].mean() - p[chunk].mean())
    return float(total)


def net_benefit(y, score, k_share: float, loss, review_cost: float) -> float:
    """Dollars saved by reviewing the top k_share: caught fraud losses minus review cost.

    loss is a scalar or per-claim array of the amount avoided when a fraud claim is caught.
    Assumes a review of a fraudulent claim always avoids the full loss. That is generous.
    """
    y = np.asarray(y)
    loss = np.broadcast_to(np.asarray(loss, dtype=float), y.shape)
    n = max(1, int(round(len(y) * k_share)))
    idx = np.argsort(-np.asarray(score), kind="stable")[:n]
    return float((loss[idx] * y[idx]).sum() - review_cost * n)


def best_k(y, score, loss, review_cost, grid=None) -> float:
    grid = grid if grid is not None else np.arange(0.01, 1.0001, 0.01)
    vals = [net_benefit(y, score, k, loss, review_cost) for k in grid]
    return float(grid[int(np.argmax(vals))])


def summary(y, p) -> dict:
    p = np.clip(np.asarray(p, dtype=float), 0.0, 1.0)
    return dict(roc_auc=float(roc_auc_score(y, p)), pr_auc=float(average_precision_score(y, p)),
                brier=float(brier_score_loss(y, p)), ece=ece(y, p))
