"""User-based collaborative filtering.

Finds users with similar taste (via cosine similarity on rating vectors)
and predicts ratings by aggregating neighbors' opinions. The classic
'people who liked what you liked also liked...' approach.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.metrics.pairwise import cosine_similarity


@dataclass
class UserCFConfig:
    """Configuration for user-based collaborative filtering.

    Attributes:
        k_neighbors: Number of nearest neighbors to consider.
        min_common_items: Minimum co-rated items to compute similarity.
        min_similarity: Threshold below which neighbors are ignored.
    """

    k_neighbors: int = 20
    min_common_items: int = 3
    min_similarity: float = 0.0


class UserBasedCF:
    """User-based collaborative filtering recommender.

    Computes user-user similarity from the rating matrix and predicts
    ratings as a weighted average of neighbor ratings, normalized by
    each user's mean rating.

    Args:
        config: UserCFConfig with hyperparameters.
    """

    def __init__(self, config: Optional[UserCFConfig] = None) -> None:
        self.config = config or UserCFConfig()
        self.rating_matrix: Optional[np.ndarray] = None
        self.user_means: Optional[np.ndarray] = None
        self.similarity_matrix: Optional[np.ndarray] = None

    def fit(self, rating_matrix: np.ndarray) -> None:
        """Compute user-user similarity from the rating matrix.

        Args:
            rating_matrix: Dense matrix of shape (num_users, num_items).
                           Zero entries are treated as unrated.
        """
        self.rating_matrix = rating_matrix.copy()
        mask = (rating_matrix != 0).astype(np.float32)

        # Per-user mean over rated items only
        row_sums = rating_matrix.sum(axis=1)
        row_counts = mask.sum(axis=1)
        self.user_means = np.divide(
            row_sums, row_counts,
            out=np.zeros_like(row_sums, dtype=np.float64),
            where=row_counts > 0,
        )

        # Mean-centered ratings (only for rated entries)
        centered = (rating_matrix - self.user_means[:, np.newaxis]) * mask

        # Cosine similarity on centered ratings
        self.similarity_matrix = cosine_similarity(centered)
        np.fill_diagonal(self.similarity_matrix, 0.0)

    def predict(self, user_id: int, item_id: int) -> float:
        """Predict rating for a single user-item pair.

        Args:
            user_id: Target user index.
            item_id: Target item index.

        Returns:
            Predicted rating.
        """
        if self.rating_matrix is None or self.similarity_matrix is None:
            raise RuntimeError("Model not fitted. Call fit() first.")

        sims = self.similarity_matrix[user_id].copy()
        ratings = self.rating_matrix[:, item_id]
        rated_mask = ratings != 0

        # Only consider users who rated this item
        sims[~rated_mask] = 0.0
        sims[sims < self.config.min_similarity] = 0.0

        # Select top-k neighbors
        top_k_idx = np.argsort(sims)[-self.config.k_neighbors:]
        top_k_sims = sims[top_k_idx]
        top_k_ratings = ratings[top_k_idx]
        top_k_means = self.user_means[top_k_idx]

        denom = np.abs(top_k_sims).sum()
        if denom == 0:
            return float(self.user_means[user_id])

        weighted = (top_k_sims * (top_k_ratings - top_k_means)).sum()
        return float(self.user_means[user_id] + weighted / denom)

    def recommend(
        self,
        user_id: int,
        n: int = 10,
        exclude_rated: bool = True,
    ) -> List[Tuple[int, float]]:
        """Generate top-N recommendations for a user.

        Args:
            user_id: Target user index.
            n: Number of items to recommend.
            exclude_rated: Whether to exclude already-rated items.

        Returns:
            List of (item_id, predicted_rating) tuples, sorted by score.
        """
        if self.rating_matrix is None:
            raise RuntimeError("Model not fitted. Call fit() first.")

        num_items = self.rating_matrix.shape[1]
        scores = []
        for item_id in range(num_items):
            if exclude_rated and self.rating_matrix[user_id, item_id] != 0:
                continue
            score = self.predict(user_id, item_id)
            scores.append((item_id, score))

        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:n]


if __name__ == "__main__":
    print("=== User-Based CF Demo ===\n")

    rng = np.random.RandomState(42)
    num_users, num_items = 50, 30
    ratings = np.zeros((num_users, num_items), dtype=np.float32)

    # Sparse random ratings (20% density)
    for u in range(num_users):
        rated = rng.choice(num_items, size=6, replace=False)
        ratings[u, rated] = rng.randint(1, 6, size=6).astype(np.float32)

    model = UserBasedCF(UserCFConfig(k_neighbors=10))
    model.fit(ratings)

    user = 0
    recs = model.recommend(user, n=5)
    print(f"Top-5 recommendations for user {user}:")
    for item_id, score in recs:
        print(f"  Item {item_id:3d}: predicted rating = {score:.2f}")

    pred = model.predict(0, 5)
    print(f"\nPredicted rating for user 0, item 5: {pred:.2f}")
