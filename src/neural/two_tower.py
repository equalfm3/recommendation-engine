"""Two-tower neural retrieval model for implicit feedback.

Trains user and item towers jointly with sampled softmax loss
using in-batch negatives. At serving time, item embeddings are
precomputed and indexed for sub-millisecond ANN retrieval.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .tower_modules import ItemTower, TowerConfig, UserTower


@dataclass
class TwoTowerConfig:
    """Configuration for the two-tower retrieval model.

    Attributes:
        num_users: Total number of users.
        num_items: Total number of items.
        embedding_dim: Output embedding dimension.
        hidden_dims: Hidden layer sizes for both towers.
        temperature: Softmax temperature for contrastive loss.
        lr: Learning rate.
        epochs: Number of training epochs.
        batch_size: Mini-batch size.
    """

    num_users: int = 1000
    num_items: int = 5000
    embedding_dim: int = 64
    hidden_dims: tuple = (128, 64)
    temperature: float = 0.1
    lr: float = 1e-3
    epochs: int = 10
    batch_size: int = 256


class TwoTowerModel(nn.Module):
    """Two-tower retrieval model with in-batch negative sampling.

    The user tower and item tower produce embeddings in the same space.
    Scoring is a temperature-scaled dot product. Training uses the
    InfoNCE / sampled softmax loss where other items in the batch
    serve as negatives.

    Args:
        config: TwoTowerConfig with model hyperparameters.
    """

    def __init__(self, config: TwoTowerConfig) -> None:
        super().__init__()
        self.config = config

        user_tower_config = TowerConfig(
            num_ids=config.num_users,
            embedding_dim=config.embedding_dim,
            hidden_dims=config.hidden_dims,
            output_dim=config.embedding_dim,
        )
        item_tower_config = TowerConfig(
            num_ids=config.num_items,
            embedding_dim=config.embedding_dim,
            hidden_dims=config.hidden_dims,
            output_dim=config.embedding_dim,
        )

        self.user_tower = UserTower(user_tower_config)
        self.item_tower = ItemTower(item_tower_config)

    def forward(
        self,
        user_ids: torch.Tensor,
        item_ids: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute user and item embeddings.

        Args:
            user_ids: (batch_size,) user ID tensor.
            item_ids: (batch_size,) item ID tensor.

        Returns:
            Tuple of (user_embeddings, item_embeddings), each (batch_size, dim).
        """
        user_emb = self.user_tower(user_ids)
        item_emb = self.item_tower(item_ids)
        return user_emb, item_emb

    def compute_loss(
        self,
        user_ids: torch.Tensor,
        item_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Compute in-batch sampled softmax loss.

        Each (user, item) pair in the batch is a positive. All other
        items in the batch are negatives for that user.

        Args:
            user_ids: (batch_size,) positive user IDs.
            item_ids: (batch_size,) positive item IDs.

        Returns:
            Scalar loss tensor.
        """
        user_emb, item_emb = self.forward(user_ids, item_ids)

        # (batch, batch) similarity matrix
        logits = user_emb @ item_emb.T / self.config.temperature
        labels = torch.arange(len(user_ids), device=logits.device)
        return F.cross_entropy(logits, labels)

    def get_item_embeddings(self, item_ids: torch.Tensor) -> np.ndarray:
        """Compute item embeddings for indexing.

        Args:
            item_ids: Tensor of item IDs.

        Returns:
            Numpy array of shape (n_items, embedding_dim).
        """
        self.eval()
        with torch.no_grad():
            emb = self.item_tower(item_ids)
        return emb.cpu().numpy()

    def get_user_embedding(self, user_id: int) -> np.ndarray:
        """Compute a single user embedding for retrieval.

        Args:
            user_id: User ID.

        Returns:
            Numpy array of shape (embedding_dim,).
        """
        self.eval()
        with torch.no_grad():
            emb = self.user_tower(torch.tensor([user_id]))
        return emb.cpu().numpy().squeeze(0)


def train_two_tower(
    model: TwoTowerModel,
    user_ids: np.ndarray,
    item_ids: np.ndarray,
    config: TwoTowerConfig,
    verbose: bool = False,
) -> List[float]:
    """Train the two-tower model on interaction pairs.

    Args:
        model: TwoTowerModel instance.
        user_ids: Array of user IDs from positive interactions.
        item_ids: Array of item IDs from positive interactions.
        config: Training configuration.
        verbose: Print loss each epoch.

    Returns:
        List of average losses per epoch.
    """
    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr)
    n = len(user_ids)
    losses: List[float] = []

    for epoch in range(config.epochs):
        model.train()
        perm = np.random.permutation(n)
        epoch_loss = 0.0
        n_batches = 0

        for start in range(0, n, config.batch_size):
            end = min(start + config.batch_size, n)
            batch_idx = perm[start:end]
            u = torch.tensor(user_ids[batch_idx], dtype=torch.long)
            i = torch.tensor(item_ids[batch_idx], dtype=torch.long)

            loss = model.compute_loss(u, i)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            n_batches += 1

        avg_loss = epoch_loss / max(n_batches, 1)
        losses.append(avg_loss)
        if verbose:
            print(f"  Epoch {epoch + 1}/{config.epochs}: loss = {avg_loss:.4f}")

    return losses


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Two-Tower Retrieval demo")
    parser.add_argument("--dim", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=5)
    args = parser.parse_args()

    print("=== Two-Tower Retrieval Demo ===\n")

    num_users, num_items = 200, 500
    rng = np.random.RandomState(42)
    n_interactions = 2000
    user_ids = rng.randint(0, num_users, n_interactions)
    item_ids = rng.randint(0, num_items, n_interactions)

    config = TwoTowerConfig(
        num_users=num_users, num_items=num_items,
        embedding_dim=args.dim, epochs=args.epochs, batch_size=128,
    )
    model = TwoTowerModel(config)
    losses = train_two_tower(model, user_ids, item_ids, config, verbose=True)

    print(f"\nFinal loss: {losses[-1]:.4f}")

    user_emb = model.get_user_embedding(0)
    all_items = torch.arange(num_items)
    item_embs = model.get_item_embeddings(all_items)

    scores = item_embs @ user_emb
    top_k = np.argsort(scores)[-10:][::-1]
    print(f"\nTop-10 items for user 0: {top_k.tolist()}")
