"""GRU4Rec: session-based recommendation with Gated Recurrent Units.

Predicts the next item in a session from the sequence of previously
viewed items. Works without user identity — only the current session
context is needed, making it ideal for anonymous or cold-start users.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class GRU4RecConfig:
    """Configuration for the GRU4Rec model.

    Attributes:
        num_items: Total number of items (vocabulary size).
        embedding_dim: Item embedding dimension.
        hidden_dim: GRU hidden state dimension.
        num_layers: Number of stacked GRU layers.
        dropout: Dropout rate.
        max_len: Maximum session length.
    """

    num_items: int = 1000
    embedding_dim: int = 64
    hidden_dim: int = 128
    num_layers: int = 1
    dropout: float = 0.1
    max_len: int = 50


class GRU4Rec(nn.Module):
    """GRU-based session recommendation model.

    Architecture: Item embedding → GRU → Linear → Softmax over items.
    The hidden state encodes the session context up to the current step.

    Args:
        config: GRU4RecConfig with model hyperparameters.
    """

    def __init__(self, config: GRU4RecConfig) -> None:
        super().__init__()
        self.config = config

        # Item 0 is reserved for padding
        self.item_embedding = nn.Embedding(
            config.num_items + 1, config.embedding_dim, padding_idx=0
        )
        self.gru = nn.GRU(
            input_size=config.embedding_dim,
            hidden_size=config.hidden_dim,
            num_layers=config.num_layers,
            batch_first=True,
            dropout=config.dropout if config.num_layers > 1 else 0.0,
        )
        self.output_layer = nn.Linear(config.hidden_dim, config.num_items)
        self.dropout = nn.Dropout(config.dropout)

        self._init_weights()

    def _init_weights(self) -> None:
        """Initialize weights."""
        nn.init.xavier_uniform_(self.output_layer.weight)
        nn.init.zeros_(self.output_layer.bias)
        nn.init.normal_(self.item_embedding.weight, std=0.01)

    def forward(
        self,
        input_seq: torch.Tensor,
        hidden: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass: predict next item scores from session sequence.

        Args:
            input_seq: (batch_size, seq_len) padded item ID sequences.
            hidden: Optional initial hidden state.

        Returns:
            Tuple of (logits, hidden_state).
            logits: (batch_size, num_items) scores for next item.
            hidden_state: (num_layers, batch_size, hidden_dim).
        """
        emb = self.item_embedding(input_seq)  # (B, T, D)
        emb = self.dropout(emb)

        # Create mask for non-padding positions
        mask = (input_seq != 0).float()  # (B, T)
        lengths = mask.sum(dim=1).long().clamp(min=1)

        gru_out, hidden = self.gru(emb, hidden)  # (B, T, H)

        # Get the output at the last non-padding position
        batch_size = input_seq.size(0)
        idx = (lengths - 1).unsqueeze(1).unsqueeze(2).expand(-1, 1, self.config.hidden_dim)
        last_hidden = gru_out.gather(1, idx).squeeze(1)  # (B, H)

        logits = self.output_layer(self.dropout(last_hidden))  # (B, num_items)
        return logits, hidden

    def predict_next(
        self,
        session_items: List[int],
        k: int = 10,
    ) -> List[Tuple[int, float]]:
        """Predict top-k next items for a session.

        Args:
            session_items: List of item IDs in the current session.
            k: Number of items to return.

        Returns:
            List of (item_id, score) tuples.
        """
        self.eval()
        # Shift item IDs by 1 (0 is padding)
        shifted = [i + 1 for i in session_items[-self.config.max_len:]]
        padded = [0] * (self.config.max_len - len(shifted)) + shifted
        input_tensor = torch.tensor([padded], dtype=torch.long)

        with torch.no_grad():
            logits, _ = self.forward(input_tensor)
            probs = F.softmax(logits[0], dim=-1)

        scores = probs.cpu().numpy()
        top_k = np.argsort(scores)[-k:][::-1]
        return [(int(idx), float(scores[idx])) for idx in top_k]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="GRU4Rec demo")
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--items", type=int, default=500)
    args = parser.parse_args()

    print("=== GRU4Rec Demo ===\n")

    config = GRU4RecConfig(
        num_items=args.items,
        embedding_dim=32,
        hidden_dim=args.hidden,
        max_len=20,
    )
    model = GRU4Rec(config)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {total_params:,}")

    # Synthetic batch
    batch_size = 4
    seq_len = 20
    rng = np.random.RandomState(42)
    inputs = torch.zeros(batch_size, seq_len, dtype=torch.long)
    for b in range(batch_size):
        length = rng.randint(3, seq_len + 1)
        items = rng.randint(1, args.items + 1, size=length)
        inputs[b, seq_len - length:] = torch.tensor(items)

    targets = torch.randint(0, args.items, (batch_size,))

    model.train()
    logits, hidden = model(inputs)
    loss = F.cross_entropy(logits, targets)
    print(f"Logits shape: {logits.shape}")
    print(f"Training loss: {loss.item():.4f}")

    # Inference
    session = [10, 25, 42, 7]
    recs = model.predict_next(session, k=5)
    print(f"\nSession: {session}")
    print("Top-5 next item predictions:")
    for item_id, score in recs:
        print(f"  Item {item_id:4d}: score = {score:.4f}")
