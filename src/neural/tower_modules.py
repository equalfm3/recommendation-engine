"""User and item tower networks for two-tower retrieval.

Each tower is a feed-forward network that maps sparse features
(IDs + optional side features) into a dense embedding vector.
The towers are trained jointly but serve independently — item
embeddings are precomputed and indexed for ANN retrieval.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn


@dataclass
class TowerConfig:
    """Configuration for a single tower network.

    Attributes:
        num_ids: Vocabulary size for the ID embedding.
        embedding_dim: Dimension of the ID embedding lookup.
        hidden_dims: Sizes of hidden layers.
        output_dim: Final embedding dimension.
        dropout: Dropout rate between layers.
    """

    num_ids: int = 1000
    embedding_dim: int = 64
    hidden_dims: tuple = (128, 64)
    output_dim: int = 64
    dropout: float = 0.1


class Tower(nn.Module):
    """Generic tower network (used for both user and item towers).

    Architecture: ID embedding → concat with features → MLP → L2-normalized output.

    Args:
        config: TowerConfig specifying architecture.
        num_features: Number of additional dense features (0 if ID-only).
    """

    def __init__(self, config: TowerConfig, num_features: int = 0) -> None:
        super().__init__()
        self.config = config
        self.id_embedding = nn.Embedding(config.num_ids, config.embedding_dim)

        input_dim = config.embedding_dim + num_features
        layers = []
        for hidden_dim in config.hidden_dims:
            layers.extend([
                nn.Linear(input_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(config.dropout),
            ])
            input_dim = hidden_dim
        layers.append(nn.Linear(input_dim, config.output_dim))
        self.mlp = nn.Sequential(*layers)

        self._init_weights()

    def _init_weights(self) -> None:
        """Xavier initialization for linear layers."""
        for module in self.mlp:
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)
        nn.init.normal_(self.id_embedding.weight, std=0.01)

    def forward(
        self,
        ids: torch.Tensor,
        features: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Forward pass through the tower.

        Args:
            ids: Integer tensor of shape (batch_size,) with entity IDs.
            features: Optional float tensor (batch_size, num_features).

        Returns:
            L2-normalized embeddings of shape (batch_size, output_dim).
        """
        emb = self.id_embedding(ids)
        if features is not None:
            emb = torch.cat([emb, features], dim=-1)
        out = self.mlp(emb)
        return nn.functional.normalize(out, p=2, dim=-1)


class UserTower(Tower):
    """User tower — encodes user ID and features into an embedding.

    Args:
        config: TowerConfig for the user tower.
        num_features: Number of user-side dense features.
    """

    def __init__(self, config: TowerConfig, num_features: int = 0) -> None:
        super().__init__(config, num_features)


class ItemTower(Tower):
    """Item tower — encodes item ID and features into an embedding.

    Args:
        config: TowerConfig for the item tower.
        num_features: Number of item-side dense features.
    """

    def __init__(self, config: TowerConfig, num_features: int = 0) -> None:
        super().__init__(config, num_features)


if __name__ == "__main__":
    print("=== Tower Modules Demo ===\n")

    user_config = TowerConfig(num_ids=1000, output_dim=64)
    item_config = TowerConfig(num_ids=5000, output_dim=64)

    user_tower = UserTower(user_config)
    item_tower = ItemTower(item_config)

    batch_size = 8
    user_ids = torch.randint(0, 1000, (batch_size,))
    item_ids = torch.randint(0, 5000, (batch_size,))

    user_emb = user_tower(user_ids)
    item_emb = item_tower(item_ids)

    print(f"User embedding shape: {user_emb.shape}")
    print(f"Item embedding shape: {item_emb.shape}")

    # Verify L2 normalization
    norms = torch.norm(user_emb, dim=-1)
    print(f"User embedding norms: {norms.detach().numpy().round(4)}")

    # Dot product scores
    scores = (user_emb * item_emb).sum(dim=-1)
    print(f"Dot product scores: {scores.detach().numpy().round(4)}")

    total_params = sum(p.numel() for p in user_tower.parameters())
    total_params += sum(p.numel() for p in item_tower.parameters())
    print(f"\nTotal parameters: {total_params:,}")
