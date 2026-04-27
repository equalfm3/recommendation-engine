"""Simulated A/B test comparison for recommendation models.

Compares two recommendation strategies on the same user population
using bootstrap confidence intervals to determine if the difference
in metrics is statistically significant.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Set, Tuple

import numpy as np

from .metrics import RankingMetrics, evaluate_rankings


@dataclass
class ABTestResult:
    """Result of a simulated A/B test between two models.

    Attributes:
        model_a_metrics: Aggregate metrics for model A.
        model_b_metrics: Aggregate metrics for model B.
        ndcg_lift: Relative NDCG improvement of B over A.
        significant: Whether the difference is statistically significant.
        p_value: Approximate p-value from bootstrap test.
        confidence_interval: 95% CI for the NDCG difference.
    """

    model_a_metrics: RankingMetrics
    model_b_metrics: RankingMetrics
    ndcg_lift: float
    significant: bool
    p_value: float
    confidence_interval: Tuple[float, float]


def bootstrap_metric_comparison(
    scores_a: List[float],
    scores_b: List[float],
    n_bootstrap: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
) -> Tuple[float, Tuple[float, float]]:
    """Bootstrap test for difference in means between two score lists.

    Args:
        scores_a: Per-user metric scores for model A.
        scores_b: Per-user metric scores for model B.
        n_bootstrap: Number of bootstrap samples.
        alpha: Significance level.
        seed: Random seed.

    Returns:
        Tuple of (p_value, (lower_ci, upper_ci)) for the difference B - A.
    """
    rng = np.random.RandomState(seed)
    diffs = np.array(scores_b) - np.array(scores_a)
    n = len(diffs)

    bootstrap_means = np.empty(n_bootstrap)
    for b in range(n_bootstrap):
        sample = rng.choice(diffs, size=n, replace=True)
        bootstrap_means[b] = sample.mean()

    p_value = float(np.mean(bootstrap_means <= 0))
    lower = float(np.percentile(bootstrap_means, 100 * alpha / 2))
    upper = float(np.percentile(bootstrap_means, 100 * (1 - alpha / 2)))

    return p_value, (lower, upper)


def run_ab_test(
    recs_a: Dict[int, List[int]],
    recs_b: Dict[int, List[int]],
    user_relevant: Dict[int, Set[int]],
    k: int = 10,
    num_items: int = 0,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> ABTestResult:
    """Run a simulated A/B test comparing two recommendation models.

    Args:
        recs_a: Model A recommendations per user.
        recs_b: Model B recommendations per user.
        user_relevant: Ground-truth relevant items per user.
        k: Cutoff for ranking metrics.
        num_items: Total catalog size.
        n_bootstrap: Bootstrap iterations.
        seed: Random seed.

    Returns:
        ABTestResult with metrics, lift, and significance.
    """
    from .metrics import ndcg_at_k

    metrics_a = evaluate_rankings(recs_a, user_relevant, k, num_items)
    metrics_b = evaluate_rankings(recs_b, user_relevant, k, num_items)

    common_users = set(recs_a.keys()) & set(recs_b.keys())
    scores_a = [
        ndcg_at_k(recs_a[u], user_relevant.get(u, set()), k)
        for u in common_users
    ]
    scores_b = [
        ndcg_at_k(recs_b[u], user_relevant.get(u, set()), k)
        for u in common_users
    ]

    p_value, ci = bootstrap_metric_comparison(
        scores_a, scores_b, n_bootstrap=n_bootstrap, seed=seed
    )

    ndcg_lift = 0.0
    if metrics_a.ndcg > 0:
        ndcg_lift = (metrics_b.ndcg - metrics_a.ndcg) / metrics_a.ndcg

    return ABTestResult(
        model_a_metrics=metrics_a,
        model_b_metrics=metrics_b,
        ndcg_lift=ndcg_lift,
        significant=(ci[0] > 0 or ci[1] < 0),
        p_value=p_value,
        confidence_interval=ci,
    )


if __name__ == "__main__":
    print("=== A/B Test Simulator Demo ===\n")

    rng = np.random.RandomState(42)
    num_users = 100
    num_items_total = 500

    user_relevant = {
        u: set(rng.choice(num_items_total, size=5, replace=False).tolist())
        for u in range(num_users)
    }

    # Model A: random recommendations
    recs_a = {
        u: rng.choice(num_items_total, size=10, replace=False).tolist()
        for u in range(num_users)
    }

    # Model B: slightly better (includes some relevant items)
    recs_b = {}
    for u in range(num_users):
        relevant_list = list(user_relevant[u])
        n_relevant = min(2, len(relevant_list))
        chosen = rng.choice(relevant_list, size=n_relevant, replace=False).tolist()
        remaining = rng.choice(num_items_total, size=10 - n_relevant, replace=False).tolist()
        recs_b[u] = chosen + remaining

    result = run_ab_test(
        recs_a, recs_b, user_relevant,
        k=10, num_items=num_items_total, n_bootstrap=2000,
    )

    print(f"Model A — NDCG: {result.model_a_metrics.ndcg:.4f}, "
          f"MAP: {result.model_a_metrics.map_score:.4f}")
    print(f"Model B — NDCG: {result.model_b_metrics.ndcg:.4f}, "
          f"MAP: {result.model_b_metrics.map_score:.4f}")
    print(f"\nNDCG Lift: {result.ndcg_lift:+.2%}")
    print(f"Significant: {result.significant}")
    print(f"P-value: {result.p_value:.4f}")
    print(f"95% CI: [{result.confidence_interval[0]:.4f}, "
          f"{result.confidence_interval[1]:.4f}]")
