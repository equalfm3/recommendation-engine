"""Train/test splitting strategies for recommendation evaluation.

Provides temporal and random splitting of user-item interactions.
Temporal splits prevent data leakage by training on past and testing
on future interactions — the only honest way to evaluate recommenders.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np


@dataclass
class Interaction:
    """A single user-item interaction.

    Attributes:
        user_id: User identifier.
        item_id: Item identifier.
        rating: Explicit rating or implicit signal strength.
        timestamp: Unix timestamp of the interaction.
    """

    user_id: int
    item_id: int
    rating: float = 1.0
    timestamp: float = 0.0


SplitResult = Tuple[List[Interaction], List[Interaction]]


def temporal_split(
    interactions: List[Interaction],
    test_ratio: float = 0.2,
) -> SplitResult:
    """Split interactions by time — train on past, test on future.

    This is the correct way to evaluate recommenders. Random splits
    let the model 'see the future', inflating offline metrics.

    Args:
        interactions: All user-item interactions.
        test_ratio: Fraction of interactions to hold out for testing.

    Returns:
        Tuple of (train_interactions, test_interactions).
    """
    sorted_interactions = sorted(interactions, key=lambda x: x.timestamp)
    split_idx = int(len(sorted_interactions) * (1 - test_ratio))
    return sorted_interactions[:split_idx], sorted_interactions[split_idx:]


def random_split(
    interactions: List[Interaction],
    test_ratio: float = 0.2,
    seed: int = 42,
) -> SplitResult:
    """Split interactions randomly (per-user stratified).

    For each user, holds out a fraction of their interactions for testing.
    Ensures every user with enough interactions appears in both sets.

    Args:
        interactions: All user-item interactions.
        test_ratio: Fraction of each user's interactions for testing.
        seed: Random seed for reproducibility.

    Returns:
        Tuple of (train_interactions, test_interactions).
    """
    rng = np.random.RandomState(seed)

    user_interactions: Dict[int, List[Interaction]] = {}
    for inter in interactions:
        user_interactions.setdefault(inter.user_id, []).append(inter)

    train: List[Interaction] = []
    test: List[Interaction] = []

    for user_id, user_ints in user_interactions.items():
        n_test = max(1, int(len(user_ints) * test_ratio))
        if len(user_ints) <= 1:
            train.extend(user_ints)
            continue
        indices = rng.permutation(len(user_ints))
        for i, idx in enumerate(indices):
            if i < n_test:
                test.append(user_ints[idx])
            else:
                train.append(user_ints[idx])

    return train, test


def leave_one_out_split(
    interactions: List[Interaction],
) -> SplitResult:
    """Hold out the last interaction per user for testing.

    Uses the most recent interaction (by timestamp) for each user
    as the test item. Common in session-based evaluation.

    Args:
        interactions: All user-item interactions with timestamps.

    Returns:
        Tuple of (train_interactions, test_interactions).
    """
    user_interactions: Dict[int, List[Interaction]] = {}
    for inter in interactions:
        user_interactions.setdefault(inter.user_id, []).append(inter)

    train: List[Interaction] = []
    test: List[Interaction] = []

    for user_id, user_ints in user_interactions.items():
        if len(user_ints) <= 1:
            train.extend(user_ints)
            continue
        sorted_ints = sorted(user_ints, key=lambda x: x.timestamp)
        train.extend(sorted_ints[:-1])
        test.append(sorted_ints[-1])

    return train, test


def build_rating_matrix(
    interactions: List[Interaction],
    num_users: Optional[int] = None,
    num_items: Optional[int] = None,
) -> np.ndarray:
    """Build a dense user-item rating matrix from interactions.

    Args:
        interactions: List of user-item interactions.
        num_users: Total number of users (inferred if None).
        num_items: Total number of items (inferred if None).

    Returns:
        Dense rating matrix of shape (num_users, num_items).
    """
    if not interactions:
        return np.zeros((0, 0))

    if num_users is None:
        num_users = max(i.user_id for i in interactions) + 1
    if num_items is None:
        num_items = max(i.item_id for i in interactions) + 1

    matrix = np.zeros((num_users, num_items), dtype=np.float32)
    for inter in interactions:
        matrix[inter.user_id, inter.item_id] = inter.rating
    return matrix


if __name__ == "__main__":
    print("=== Splitting Strategies Demo ===\n")

    rng = np.random.RandomState(0)
    interactions = [
        Interaction(
            user_id=rng.randint(0, 10),
            item_id=rng.randint(0, 50),
            rating=rng.uniform(1, 5),
            timestamp=float(i),
        )
        for i in range(200)
    ]

    train_t, test_t = temporal_split(interactions, test_ratio=0.2)
    print(f"Temporal split: {len(train_t)} train, {len(test_t)} test")
    print(f"  Train time range: [{train_t[0].timestamp:.0f}, {train_t[-1].timestamp:.0f}]")
    print(f"  Test time range:  [{test_t[0].timestamp:.0f}, {test_t[-1].timestamp:.0f}]")

    train_r, test_r = random_split(interactions, test_ratio=0.2)
    print(f"\nRandom split: {len(train_r)} train, {len(test_r)} test")

    train_l, test_l = leave_one_out_split(interactions)
    print(f"Leave-one-out: {len(train_l)} train, {len(test_l)} test")

    matrix = build_rating_matrix(interactions)
    sparsity = 1.0 - np.count_nonzero(matrix) / matrix.size
    print(f"\nRating matrix: {matrix.shape}, sparsity: {sparsity:.2%}")
