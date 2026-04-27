"""Ranking evaluation metrics for recommendation systems.

Implements NDCG, MAP, MRR, Hit Rate, and Coverage — the standard
metrics used to evaluate top-K recommendation quality.

All metrics operate on ranked lists of items and ground-truth relevant sets.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Set

import numpy as np


@dataclass
class RankingMetrics:
    """Container for a full set of ranking evaluation results.

    Attributes:
        ndcg: Normalized Discounted Cumulative Gain.
        map_score: Mean Average Precision.
        mrr: Mean Reciprocal Rank.
        hit_rate: Fraction of users with at least one relevant hit.
        coverage: Fraction of the item catalog appearing in recommendations.
    """

    ndcg: float = 0.0
    map_score: float = 0.0
    mrr: float = 0.0
    hit_rate: float = 0.0
    coverage: float = 0.0


def dcg_at_k(relevances: List[float], k: int) -> float:
    """Compute Discounted Cumulative Gain at position k.

    Args:
        relevances: Graded relevance values in rank order.
        k: Cutoff position.

    Returns:
        DCG score.
    """
    relevances = relevances[:k]
    return sum(
        rel / math.log2(pos + 2) for pos, rel in enumerate(relevances)
    )


def ndcg_at_k(
    ranked_items: List[int],
    relevant_items: Set[int],
    k: int,
) -> float:
    """Compute Normalized Discounted Cumulative Gain at k.

    Args:
        ranked_items: Ordered list of recommended item IDs.
        relevant_items: Set of ground-truth relevant item IDs.
        k: Cutoff position.

    Returns:
        NDCG score in [0, 1].
    """
    relevances = [1.0 if item in relevant_items else 0.0 for item in ranked_items[:k]]
    actual_dcg = dcg_at_k(relevances, k)
    ideal_relevances = sorted(relevances, reverse=True)
    ideal_dcg = dcg_at_k(ideal_relevances, k)
    if ideal_dcg == 0.0:
        return 0.0
    return actual_dcg / ideal_dcg


def average_precision(
    ranked_items: List[int],
    relevant_items: Set[int],
    k: int,
) -> float:
    """Compute Average Precision at k for a single user.

    Args:
        ranked_items: Ordered list of recommended item IDs.
        relevant_items: Set of ground-truth relevant item IDs.
        k: Cutoff position.

    Returns:
        AP score in [0, 1].
    """
    hits = 0
    sum_precision = 0.0
    for i, item in enumerate(ranked_items[:k]):
        if item in relevant_items:
            hits += 1
            sum_precision += hits / (i + 1)
    if not relevant_items:
        return 0.0
    return sum_precision / min(len(relevant_items), k)


def reciprocal_rank(
    ranked_items: List[int],
    relevant_items: Set[int],
    k: int,
) -> float:
    """Compute Reciprocal Rank at k.

    Args:
        ranked_items: Ordered list of recommended item IDs.
        relevant_items: Set of ground-truth relevant item IDs.
        k: Cutoff position.

    Returns:
        RR score (1/rank of first relevant item, or 0).
    """
    for i, item in enumerate(ranked_items[:k]):
        if item in relevant_items:
            return 1.0 / (i + 1)
    return 0.0


def hit_rate_at_k(
    ranked_items: List[int],
    relevant_items: Set[int],
    k: int,
) -> float:
    """Check if any relevant item appears in the top-k.

    Args:
        ranked_items: Ordered list of recommended item IDs.
        relevant_items: Set of ground-truth relevant item IDs.
        k: Cutoff position.

    Returns:
        1.0 if hit, 0.0 otherwise.
    """
    return 1.0 if relevant_items & set(ranked_items[:k]) else 0.0


def catalog_coverage(
    all_recommendations: List[List[int]],
    num_items: int,
) -> float:
    """Compute fraction of catalog covered by recommendations.

    Args:
        all_recommendations: List of recommendation lists (one per user).
        num_items: Total number of items in the catalog.

    Returns:
        Coverage ratio in [0, 1].
    """
    if num_items == 0:
        return 0.0
    recommended = set()
    for recs in all_recommendations:
        recommended.update(recs)
    return len(recommended) / num_items


def evaluate_rankings(
    user_recommendations: Dict[int, List[int]],
    user_relevant: Dict[int, Set[int]],
    k: int = 10,
    num_items: int = 0,
) -> RankingMetrics:
    """Evaluate a full set of recommendations across all users.

    Args:
        user_recommendations: Mapping from user ID to ranked item list.
        user_relevant: Mapping from user ID to relevant item set.
        k: Cutoff position for all metrics.
        num_items: Total catalog size (for coverage).

    Returns:
        Aggregated RankingMetrics.
    """
    ndcg_scores: List[float] = []
    ap_scores: List[float] = []
    rr_scores: List[float] = []
    hr_scores: List[float] = []

    for user_id, recs in user_recommendations.items():
        relevant = user_relevant.get(user_id, set())
        ndcg_scores.append(ndcg_at_k(recs, relevant, k))
        ap_scores.append(average_precision(recs, relevant, k))
        rr_scores.append(reciprocal_rank(recs, relevant, k))
        hr_scores.append(hit_rate_at_k(recs, relevant, k))

    n = len(ndcg_scores) or 1
    all_recs = list(user_recommendations.values())

    return RankingMetrics(
        ndcg=sum(ndcg_scores) / n,
        map_score=sum(ap_scores) / n,
        mrr=sum(rr_scores) / n,
        hit_rate=sum(hr_scores) / n,
        coverage=catalog_coverage(all_recs, num_items) if num_items > 0 else 0.0,
    )


if __name__ == "__main__":
    print("=== Ranking Metrics Demo ===\n")

    recs = {
        0: [10, 20, 30, 40, 50],
        1: [11, 21, 31, 41, 51],
        2: [12, 22, 32, 42, 52],
    }
    relevant = {
        0: {10, 30, 60},
        1: {21, 51},
        2: {99},
    }

    result = evaluate_rankings(recs, relevant, k=5, num_items=100)
    print(f"NDCG@5:     {result.ndcg:.4f}")
    print(f"MAP@5:      {result.map_score:.4f}")
    print(f"MRR@5:      {result.mrr:.4f}")
    print(f"Hit Rate@5: {result.hit_rate:.4f}")
    print(f"Coverage:   {result.coverage:.4f}")

    print("\n--- Per-user NDCG ---")
    for uid in recs:
        score = ndcg_at_k(recs[uid], relevant[uid], k=5)
        print(f"  User {uid}: NDCG@5 = {score:.4f}")
