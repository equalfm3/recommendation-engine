"""Matrix factorization for collaborative filtering.

Implements Alternating Least Squares (ALS) and Stochastic Gradient Descent
(SGD) for decomposing the user-item rating matrix into low-rank latent
factor matrices. Includes user and item biases per the SVD++ formulation.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np


@dataclass
class MFConfig:
    """Configuration for matrix factorization.

    Attributes:
        n_factors: Dimensionality of latent factor vectors.
        n_epochs: Number of training iterations.
        lr: Learning rate (SGD only).
        reg: L2 regularization strength.
        method: Optimization method ('als' or 'sgd').
    """

    n_factors: int = 64
    n_epochs: int = 20
    lr: float = 0.005
    reg: float = 0.02
    method: str = "als"


class MatrixFactorization:
    """ALS/SGD matrix factorization with biases.

    Decomposes R ≈ μ + b_u + b_i + P @ Q^T where P and Q are
    low-rank factor matrices and b_u, b_i are bias vectors.

    Args:
        config: MFConfig with hyperparameters.
    """

    def __init__(self, config: Optional[MFConfig] = None) -> None:
        self.config = config or MFConfig()
        self.P: Optional[np.ndarray] = None  # (num_users, n_factors)
        self.Q: Optional[np.ndarray] = None  # (num_items, n_factors)
        self.user_bias: Optional[np.ndarray] = None
        self.item_bias: Optional[np.ndarray] = None
        self.global_mean: float = 0.0

    def fit(
        self,
        rating_matrix: np.ndarray,
        verbose: bool = False,
    ) -> List[float]:
        """Train the model on a rating matrix.

        Args:
            rating_matrix: Dense matrix (num_users, num_items). Zeros = unrated.
            verbose: Print loss each epoch.

        Returns:
            List of training losses per epoch.
        """
        mask = (rating_matrix != 0).astype(np.float32)
        observed = rating_matrix[mask > 0]
        self.global_mean = float(observed.mean()) if observed.size > 0 else 0.0

        num_users, num_items = rating_matrix.shape
        rng = np.random.RandomState(42)

        self.P = rng.normal(0, 0.1, (num_users, self.config.n_factors))
        self.Q = rng.normal(0, 0.1, (num_items, self.config.n_factors))
        self.user_bias = np.zeros(num_users)
        self.item_bias = np.zeros(num_items)

        if self.config.method == "als":
            return self._fit_als(rating_matrix, mask, verbose)
        return self._fit_sgd(rating_matrix, mask, verbose)

    def _fit_als(
        self,
        R: np.ndarray,
        mask: np.ndarray,
        verbose: bool,
    ) -> List[float]:
        """Alternating Least Squares optimization.

        Fixes P and solves for Q, then fixes Q and solves for P.
        Each step is a closed-form ridge regression.
        """
        losses: List[float] = []
        reg = self.config.reg
        k = self.config.n_factors

        for epoch in range(self.config.n_epochs):
            # Fix Q, solve for P
            for u in range(R.shape[0]):
                rated_items = np.where(mask[u] > 0)[0]
                if len(rated_items) == 0:
                    continue
                Q_sub = self.Q[rated_items]  # (n_rated, k)
                r_sub = R[u, rated_items] - self.global_mean - self.user_bias[u] - self.item_bias[rated_items]
                A = Q_sub.T @ Q_sub + reg * len(rated_items) * np.eye(k)
                b = Q_sub.T @ r_sub
                self.P[u] = np.linalg.solve(A, b)

            # Fix P, solve for Q
            for i in range(R.shape[1]):
                rated_users = np.where(mask[:, i] > 0)[0]
                if len(rated_users) == 0:
                    continue
                P_sub = self.P[rated_users]
                r_sub = R[rated_users, i] - self.global_mean - self.user_bias[rated_users] - self.item_bias[i]
                A = P_sub.T @ P_sub + reg * len(rated_users) * np.eye(k)
                b = P_sub.T @ r_sub
                self.Q[i] = np.linalg.solve(A, b)

            # Update biases
            pred = self.global_mean + self.P @ self.Q.T
            residual = (R - pred) * mask
            user_counts = mask.sum(axis=1)
            item_counts = mask.sum(axis=0)
            self.user_bias = np.divide(
                residual.sum(axis=1), user_counts + reg,
                out=np.zeros_like(self.user_bias), where=user_counts > 0,
            )
            self.item_bias = np.divide(
                residual.sum(axis=0), item_counts + reg,
                out=np.zeros_like(self.item_bias), where=item_counts > 0,
            )

            loss = self._compute_loss(R, mask)
            losses.append(loss)
            if verbose:
                print(f"  Epoch {epoch + 1}/{self.config.n_epochs}: loss = {loss:.4f}")

        return losses

    def _fit_sgd(
        self,
        R: np.ndarray,
        mask: np.ndarray,
        verbose: bool,
    ) -> List[float]:
        """Stochastic Gradient Descent optimization."""
        losses: List[float] = []
        lr = self.config.lr
        reg = self.config.reg
        users, items = np.where(mask > 0)
        rng = np.random.RandomState(42)

        for epoch in range(self.config.n_epochs):
            order = rng.permutation(len(users))
            for idx in order:
                u, i = users[idx], items[idx]
                pred = (
                    self.global_mean
                    + self.user_bias[u]
                    + self.item_bias[i]
                    + self.P[u] @ self.Q[i]
                )
                err = R[u, i] - pred

                self.user_bias[u] += lr * (err - reg * self.user_bias[u])
                self.item_bias[i] += lr * (err - reg * self.item_bias[i])
                p_old = self.P[u].copy()
                self.P[u] += lr * (err * self.Q[i] - reg * self.P[u])
                self.Q[i] += lr * (err * p_old - reg * self.Q[i])

            loss = self._compute_loss(R, mask)
            losses.append(loss)
            if verbose:
                print(f"  Epoch {epoch + 1}/{self.config.n_epochs}: loss = {loss:.4f}")

        return losses

    def _compute_loss(self, R: np.ndarray, mask: np.ndarray) -> float:
        """Compute regularized MSE loss over observed entries."""
        pred = (
            self.global_mean
            + self.user_bias[:, np.newaxis]
            + self.item_bias[np.newaxis, :]
            + self.P @ self.Q.T
        )
        diff = (R - pred) * mask
        mse = (diff ** 2).sum() / max(mask.sum(), 1)
        reg_term = self.config.reg * (
            (self.P ** 2).sum()
            + (self.Q ** 2).sum()
            + (self.user_bias ** 2).sum()
            + (self.item_bias ** 2).sum()
        )
        return float(mse + reg_term)

    def predict(self, user_id: int, item_id: int) -> float:
        """Predict rating for a user-item pair.

        Args:
            user_id: User index.
            item_id: Item index.

        Returns:
            Predicted rating.
        """
        if self.P is None or self.Q is None:
            raise RuntimeError("Model not fitted.")
        return float(
            self.global_mean
            + self.user_bias[user_id]
            + self.item_bias[item_id]
            + self.P[user_id] @ self.Q[item_id]
        )

    def recommend(
        self,
        user_id: int,
        n: int = 10,
        rated_items: Optional[np.ndarray] = None,
    ) -> List[Tuple[int, float]]:
        """Generate top-N recommendations for a user.

        Args:
            user_id: Target user index.
            n: Number of items to recommend.
            rated_items: Boolean mask of already-rated items to exclude.

        Returns:
            List of (item_id, predicted_score) tuples.
        """
        if self.P is None or self.Q is None:
            raise RuntimeError("Model not fitted.")
        scores = (
            self.global_mean
            + self.user_bias[user_id]
            + self.item_bias
            + self.Q @ self.P[user_id]
        )
        if rated_items is not None:
            scores[rated_items] = -np.inf
        top_idx = np.argsort(scores)[-n:][::-1]
        return [(int(i), float(scores[i])) for i in top_idx]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Matrix Factorization demo")
    parser.add_argument("--factors", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--method", choices=["als", "sgd"], default="als")
    args = parser.parse_args()

    print(f"=== Matrix Factorization Demo ({args.method.upper()}) ===\n")

    rng = np.random.RandomState(42)
    num_users, num_items = 50, 30
    R = np.zeros((num_users, num_items), dtype=np.float32)
    for u in range(num_users):
        rated = rng.choice(num_items, size=6, replace=False)
        R[u, rated] = rng.randint(1, 6, size=6).astype(np.float32)

    config = MFConfig(n_factors=args.factors, n_epochs=args.epochs, method=args.method)
    model = MatrixFactorization(config)
    losses = model.fit(R, verbose=True)

    print(f"\nFinal loss: {losses[-1]:.4f}")
    recs = model.recommend(0, n=5, rated_items=(R[0] != 0))
    print(f"\nTop-5 for user 0:")
    for item_id, score in recs:
        print(f"  Item {item_id:3d}: score = {score:.2f}")
