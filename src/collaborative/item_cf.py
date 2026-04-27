"""Item-based collaborative filtering.

Computes item-item similarity from co-rating patterns and predicts
ratings based on how a user rated similar items. More stable than
user-based CF in production since item profiles change less often.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity


@dataclass
class ItemCFConfig:
    """Configuration for item-based collaborative filtering.

    Attributes:
        k_neighbors: Number of most-similar items to consider.
        min_similarity: Minimum similarity threshold.
    """

    k_neighbors: int = 20
    min_similarity: float = 0.0


class ItemBasedCF:
    """Item-based collaborative filtering recommender.

    Computes item-item cosine similarity from the rating matrix
    (transposed) and predicts ratings as a weighted average of
    the user's ratings on similar items.

    Args:
        config: ItemCFConfig with hyperparameters.
    """

    def __init__(self, config: Optional[ItemCFConfig] = None) -> None:
        self.config = config or ItemCFConfig()
        self.rating_matrix: Optional[np.ndarray] = None
        self.item_similarity: Optional[np.ndarray] = None

    def fit(self, rating_matrix: np.ndarray) -> None:
        """Compute item-item similarity from the rating matrix.

        Args:
            rating_matrix: Dense matrix of shape (num_users, num_items).
                           Zero entries are treated as unrated.
        """
        self.rating_matrix = rating_matrix.copy()

        # Cosine similarity between item vectors (columns of rating matrix)
        # Transpose so each row is an item's rating vector across users
        item_vectors = rating_matrix.T  # (num_items, num_users)
        self.item_similarity = cosine_similarity(item_vectors)
        np.fill_diagonal(self.item_similarity, 0.0)

    def predict(self, user_id: int, item_id: int) -> float:
        """Predict rating for a single user-item pair.

        Uses the user's ratings on the k most similar items to the
        target item, weighted by item-item similarity.

        Args:
            user_id: Target user index.
            item_id: Target item index.

        Returns:
            Predicted rating.
        """
        if self.rating_matrix is None or self.item_similarity is None:
            raise RuntimeError("Model not fitted. Call fit() first.")

        user_ratings = self.rating_matrix[user_id]
        sims = self.item_similarity[item_id].copy()

        # Only consider items the user has rated
        rated_mask = user_ratings != 0
        sims[~rated_mask] = 0.0
        sims[sims < self.config.min_similarity] = 0.0

        # Top-k similar items
        top_k_idx = np.argsort(sims)[-self.config.k_neighbors:]
        top_k_sims = sims[top_k_idx]
        top_k_ratings = user_ratings[top_k_idx]

        denom = np.abs(top_k_sims).sum()
        if denom == 0:
            return 0.0

        return float((top_k_sims * top_k_ratings).sum() / denom)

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
    print("=== Item-Based CF Demo ===\n")

    rng = np.random.RandomState(42)
    num_users, num_items = 50, 30
    ratings = np.zeros((num_users, num_items), dtype=np.float32)

    for u in range(num_users):
        rated = rng.choice(num_items, size=6, replace=False)
        ratings[u, rated] = rng.randint(1, 6, size=6).astype(np.float32)

    model = ItemBasedCF(ItemCFConfig(k_neighbors=10))
    model.fit(ratings)

    user = 0
    recs = model.recommend(user, n=5)
    print(f"Top-5 recommendations for user {user}:")
    for item_id, score in recs:
        print(f"  Item {item_id:3d}: predicted rating = {score:.2f}")

    pred = model.predict(0, 5)
    print(f"\nPredicted rating for user 0, item 5: {pred:.2f}")

    # Show item similarity for a specific item
    target_item = 0
    sims = model.item_similarity[target_item]
    top_similar = np.argsort(sims)[-5:][::-1]
    print(f"\nTop-5 items similar to item {target_item}:")
    for idx in top_similar:
        print(f"  Item {idx:3d}: similarity = {sims[idx]:.3f}")
